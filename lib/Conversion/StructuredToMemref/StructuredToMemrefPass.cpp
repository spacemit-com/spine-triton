//===----------------------------------------------------------------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. ALL rights reserved.
// SPDX-FileCopyrightText: Copyright (c) Microsoft Corporation. All rights
// reserved. SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "triton/Dialect/Triton/IR/Dialect.h"

#include "triton-shared/Conversion/StructuredToMemref/StructuredToMemref.h"
#include "triton-shared/Dialect/TritonStructured/IR/TritonStructuredDialect.h"
#include "triton-shared/Dialect/TritonTilingExt/IR/TritonTilingExtDialect.h"
#include "triton-shared/Dialect/XSMT/IR/XSMTDialect.h"
#include "triton-shared/Dialect/XSMTAsync/IR/XSMTAsyncDialect.h"
#include "triton-shared/Dialect/XSMTAsync/IR/XSMTAsyncOps.h"
#include "triton-shared/Utils/MemorySpaceUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/LogicalResult.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Ptr/IR/PtrAttrs.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "triton/Dialect/Triton/IR/Types.h"

#define DEBUG_TYPE "structured-to-memref"

using namespace mlir;
using namespace triton;

namespace mlir {
namespace triton {
#define GEN_PASS_DEF_STRUCTUREDTOMEMREF
#include "triton-shared/Conversion/StructuredToMemref/Passes.h.inc"
} // namespace triton
} // namespace mlir

namespace {

struct ReifyMemrefUnrealizedCast
    : public OpRewritePattern<UnrealizedConversionCastOp> {
  using OpRewritePattern<UnrealizedConversionCastOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(UnrealizedConversionCastOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getInputs().size() != 1 || op->getNumResults() != 1)
      return failure();

    auto input = op.getInputs().front();
    auto inputType = dyn_cast<BaseMemRefType>(input.getType());
    auto resultType = dyn_cast<BaseMemRefType>(op.getResult(0).getType());
    if (!inputType || !resultType)
      return failure();

    if (input.getType() == op.getResult(0).getType()) {
      rewriter.replaceOp(op, input);
      return success();
    }

    if (auto rankedInputType = dyn_cast<MemRefType>(input.getType())) {
      if (auto rankedResultType =
              dyn_cast<MemRefType>(op.getResult(0).getType())) {
        if (!memref::CastOp::areCastCompatible(rankedInputType,
                                               rankedResultType))
          return failure();
        rewriter.replaceOpWithNewOp<memref::CastOp>(op, rankedResultType,
                                                    input);
        return success();
      }
      if (auto unrankedResultType =
              dyn_cast<UnrankedMemRefType>(op.getResult(0).getType())) {
        rewriter.replaceOpWithNewOp<memref::CastOp>(op, unrankedResultType,
                                                    input);
        return success();
      }
      return failure();
    }

    if (auto unrankedInputType =
            dyn_cast<UnrankedMemRefType>(input.getType())) {
      if (auto rankedResultType =
              dyn_cast<MemRefType>(op.getResult(0).getType())) {
        if (!memref::CastOp::areCastCompatible(unrankedInputType,
                                               rankedResultType))
          return failure();
        rewriter.replaceOpWithNewOp<memref::CastOp>(op, rankedResultType,
                                                    input);
        return success();
      }
      if (auto unrankedResultType =
              dyn_cast<UnrankedMemRefType>(op.getResult(0).getType())) {
        rewriter.replaceOpWithNewOp<memref::CastOp>(op, unrankedResultType,
                                                    input);
        return success();
      }
    }

    return failure();
  }
};

static Attribute getPtrBridgeMemorySpace(MLIRContext *ctx) {
  return mlir::triton::getDefaultBridgeMemorySpace(ctx);
}

/// Offset used by semantic.py to tag xsmt.alloc pointers.
/// scope "global"->10, "tcm"->11, "l2"->12, "fragment"->13.
/// This avoids collision with Triton's default address_space=1.
static constexpr int kScopeAddrSpaceOffset = 10;

/// Derive the memref memory space from a triton::PointerType.
/// If the pointer carries a tagged address space (>= kScopeAddrSpaceOffset),
/// decode it back to the corresponding xsmt::MemorySpaceAttr so that the
/// TypeConverter produces memref types whose memory space matches what
/// scopeToMemorySpace() returns in the xsmt.alloc lowering path.
///
/// Frontend scope -> canonical spine-mlir memory space:
///   10 (global)  -> #xsmt.memory_space<global>
///   11 (tcm)     -> #xsmt.memory_space<thread_local>
///   12 (l2)      -> #xsmt.memory_space<cluster_shared_l2>
///   13 (fragment)-> #xsmt.memory_space<fragment>
static Attribute getMemorySpaceForPtr(triton::PointerType ptrType) {
  MLIRContext *ctx = ptrType.getContext();
  int addrSpace = ptrType.getAddressSpace();
  if (addrSpace >= kScopeAddrSpaceOffset) {
    int decoded = addrSpace - kScopeAddrSpaceOffset;
    switch (decoded) {
    case 0:
      return mlir::triton::scopeToMemorySpace("global", ctx);
    case 1:
      return mlir::triton::scopeToMemorySpace("tcm", ctx);
    case 2:
      return mlir::triton::scopeToMemorySpace("l2", ctx);
    case 3:
      return mlir::triton::scopeToMemorySpace("fragment", ctx);
    default:
      return mlir::triton::scopeToMemorySpace("global", ctx);
    }
  }
  return getPtrBridgeMemorySpace(ctx);
}

class PtrToMemrefConverter : public TypeConverter {
public:
  PtrToMemrefConverter() {
    addConversion([](Type type) { return type; });
    // Handle tensor<NxM...x!tt.ptr<elemType>> -> memref<NxM...xelemType>
    // This is for structured pointers like tensor<512x!tt.ptr<i64>>
    addConversion([](RankedTensorType tensorType) -> std::optional<Type> {
      auto ptrType = dyn_cast<triton::PointerType>(tensorType.getElementType());
      if (!ptrType)
        return std::nullopt;

      MLIRContext *ctx = tensorType.getContext();
      Type pointeeType = ptrType.getPointeeType();
      SmallVector<int64_t> shape(tensorType.getShape());

      SmallVector<int64_t> dynStrides(tensorType.getRank(),
                                      ShapedType::kDynamic);
      auto layout = StridedLayoutAttr::get(ctx, /*offset=*/ShapedType::kDynamic,
                                           dynStrides);

      return MemRefType::get(shape, pointeeType, layout,
                             getMemorySpaceForPtr(ptrType));
    });
    addConversion([](triton::PointerType ptrType) -> Type {
      MLIRContext *ctx = ptrType.getContext();
      Type pointeeType = ptrType.getPointeeType();

      if (auto tensorType = dyn_cast<RankedTensorType>(pointeeType)) {
        SmallVector<int64_t> shape(tensorType.getShape());
        Type elementType = tensorType.getElementType();

        SmallVector<int64_t> dynStrides(tensorType.getRank(),
                                        ShapedType::kDynamic);
        auto layout = StridedLayoutAttr::get(
            ctx, /*offset=*/ShapedType::kDynamic, dynStrides);

        return MemRefType::get(shape, elementType, layout,
                               getMemorySpaceForPtr(ptrType));
      }

      SmallVector<int64_t> dynStrides(/*Size=*/1, ShapedType::kDynamic);
      auto layout =
          StridedLayoutAttr::get(ctx,
                                 /*offset=*/ShapedType::kDynamic, dynStrides);
      return MemRefType::get({ShapedType::kDynamic}, pointeeType, layout,
                             getMemorySpaceForPtr(ptrType));
    });
    addConversion([](xsmt::BufferType bufTy) -> Type {
      MLIRContext *ctx = bufTy.getContext();
      ArrayRef<int64_t> shape = bufTy.getShape();
      Type elemTy = bufTy.getElementType();

      SmallVector<int64_t> dynStrides(shape.size(), ShapedType::kDynamic);
      auto layout = StridedLayoutAttr::get(ctx, /*offset=*/ShapedType::kDynamic,
                                           dynStrides);

      // Use the scope encoded in BufferType to derive the memory space.
      StringRef scopeName = bufTy.getScopeKind().getValue();
      Attribute memSpace = mlir::triton::scopeToMemorySpace(scopeName, ctx);
      return MemRefType::get(shape, elemTy, layout, memSpace);
    });
    addConversion([](xsmt::MBarrierType t) -> Type {
      auto *ctx = t.getContext();
      auto i64 = IntegerType::get(ctx, 64);
      int64_t n = t.getNumBarriers();
      return RankedTensorType::get({n}, i64);
    });
    addTargetMaterialization([&](OpBuilder &builder,
                                 UnrankedMemRefType resultType,
                                 ValueRange inputs, Location loc) -> Value {
      return UnrealizedConversionCastOp::create(builder, loc, resultType,
                                                inputs)
          .getResult(0);
    });

    // Handle memref type conversions where strides differ (static vs dynamic)
    addTargetMaterialization([&](OpBuilder &builder, MemRefType resultType,
                                 ValueRange inputs, Location loc) -> Value {
      if (inputs.size() != 1)
        return nullptr;
      if (isa<triton::PointerType>(inputs[0].getType()))
        return UnrealizedConversionCastOp::create(builder, loc, resultType,
                                                  inputs)
            .getResult(0);
      auto inputType = dyn_cast<MemRefType>(inputs[0].getType());
      if (!inputType)
        return nullptr;
      // Check element type and rank match
      if (inputType.getElementType() != resultType.getElementType() ||
          inputType.getRank() != resultType.getRank())
        return nullptr;
      // Let memref::CastOp decide compatibility. It correctly allows
      // static->dynamic (loosening) and other valid memref casts.
      if (memref::CastOp::areCastCompatible(inputType, resultType))
        return memref::CastOp::create(builder, loc, resultType, inputs[0])
            .getResult();

      // Memory space mismatch (e.g. IntegerAttr from xsmt.alloc vs
      // #ptr.generic_space from Triton ptr path): emit an
      // unrealized_conversion_cast and let ReconcilePtrCastsPass
      // resolve it later.
      return UnrealizedConversionCastOp::create(builder, loc, resultType,
                                                inputs)
          .getResult(0);
    });

    addSourceMaterialization([&](OpBuilder &builder, Type resultType,
                                 ValueRange inputs, Location loc) -> Value {
      return UnrealizedConversionCastOp::create(builder, loc, resultType,
                                                inputs)
          .getResult(0);
    });
  }
};

class StructuredToMemrefPass
    : public triton::impl::StructuredToMemrefBase<StructuredToMemrefPass> {
  using StructuredToMemrefBase<StructuredToMemrefPass>::StructuredToMemrefBase;

public:
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<func::FuncDialect, arith::ArithDialect, math::MathDialect,
                    linalg::LinalgDialect, affine::AffineDialect,
                    scf::SCFDialect, tensor::TensorDialect,
                    bufferization::BufferizationDialect, triton::TritonDialect,
                    ttx::TritonTilingExtDialect, memref::MemRefDialect,
                    xsmt::XSMTDialect, xsmt_async::XSMTAsyncDialect>();
  }

  void runOnOperation() override {
    auto moduleOp = getOperation();

    RewritePatternSet patterns1(&getContext());
    triton::ViewOpPtrPatternConversionPatterns(patterns1);
    if (failed(applyPatternsGreedily(moduleOp, std::move(patterns1)))) {
      signalPassFailure();
    }

    RewritePatternSet patterns0(&getContext());
    ConversionTarget target(getContext());

    target.addLegalDialect<
        func::FuncDialect, arith::ArithDialect, math::MathDialect,
        linalg::LinalgDialect, affine::AffineDialect, scf::SCFDialect,
        cf::ControlFlowDialect, tensor::TensorDialect,
        bufferization::BufferizationDialect, ttx::TritonTilingExtDialect,
        memref::MemRefDialect, xsmt_async::XSMTAsyncDialect>();

    target.addIllegalOp<tts::LoadOp, tts::StoreOp, tts::MakeTensorPtrOp,
                        xsmt::AllocOp, xsmt::SubviewOp, xsmt::SubviewPackOp,
                        xsmt::MBarrierCopiesOp, xsmt::MBarrierSubviewOp>();

    target.addLegalOp<UnrealizedConversionCastOp>();

    PtrToMemrefConverter typeConverter;

    triton::populateStructuredToMemrefConversionPatterns(patterns0,
                                                         typeConverter);

    if (failed(
            applyPartialConversion(moduleOp, target, std::move(patterns0)))) {
      signalPassFailure();
    }

    // Full-tile direct lowering fixup: the arith->linalg conversion uses the
    // first operand of the elementwise op as the generic's outs (an
    // in-place-write convention that relies on tts loads materializing into
    // writable scratch buffers). When the load took the copy-free direct
    // path (to_tensor of an input view, non-writable), rewriting the outs in
    // place would write into a read-only alias of kernel input. Replace such
    // outs with tensor.empty so the generic produces a fresh tensor; the
    // value is then written out by the direct store path
    // (materialize_in_destination into the output view) or by the regular
    // bufferization flow.
    moduleOp.walk([&](linalg::GenericOp genericOp) {
      SmallVector<Value> newOutputs;
      bool changed = false;
      for (Value out : genericOp.getOutputs()) {
        if (auto toTensor = out.getDefiningOp<bufferization::ToTensorOp>()) {
          if (!toTensor.getWritable()) {
            auto outType = dyn_cast<RankedTensorType>(out.getType());
            if (!outType)
              continue;
            OpBuilder b(genericOp);
            SmallVector<Value> dynSizes;
            for (int64_t i = 0; i < outType.getRank(); ++i) {
              if (outType.isDynamicDim(i)) {
                dynSizes.push_back(
                    tensor::DimOp::create(b, genericOp.getLoc(), out, i));
              }
            }
            Value empty = tensor::EmptyOp::create(b, genericOp.getLoc(),
                                                  outType, dynSizes);
            newOutputs.push_back(empty);
            changed = true;
            continue;
          }
        }
        newOutputs.push_back(out);
      }
      if (!changed)
        return;

      OpBuilder b(genericOp);
      auto newOp = linalg::GenericOp::create(
          b, genericOp.getLoc(), genericOp->getResultTypes(),
          genericOp.getInputs(), newOutputs, genericOp.getIndexingMapsAttr(),
          genericOp.getIteratorTypes(), genericOp.getDocAttr(),
          genericOp.getLibraryCallAttr());
      IRMapping mapping;
      genericOp.getRegion().cloneInto(&newOp.getRegion(), mapping);
      for (auto [oldRes, newRes] :
           llvm::zip(genericOp.getResults(), newOp.getResults())) {
        oldRes.replaceAllUsesWith(newRes);
      }
      genericOp.erase();
    });

    // Masked elemwise clamp lowering (copy-tax fix): the five-piece pattern
    // (alloc + fill + copy-in per masked load -> generic -> materialize)
    // costs one DDR round trip per tensor operand (measured 2.06x on
    // dual-input elemwise at 8M f32 on k3; ablation in
    // elemwise_ir_1127/mask_diff_data.md). When a generic's every tensor
    // input is produced by the five-piece (to_tensor(alloc) where alloc is
    // copy-fed from a clamped source subview), rewrite the chain to the
    // ablation-verified clamped form: generic reads clamped source views
    // directly (pure memref ins, scalar inputs pass through) and writes the
    // clamped output view (pure memref outs), deleting the scratch
    // alloc/fill/copy. Masked-out lanes are never read and never written:
    // for ragged tails the same elements are written as before.
    // Tensor fusion has already combined the arithmetic. Only match the
    // bounded input and output views of the remaining pointwise generic.
    struct ScratchInput {
      bufferization::ToTensorOp tensor;
      memref::SubViewOp target;
      memref::CopyOp copy;
      SmallVector<linalg::FillOp> fills;
    };
    struct ClampMatch {
      linalg::GenericOp genericOp;
      SmallVector<ScratchInput> scratch;
      // Scalar inputs (constants) in input order, interleaved with views:
      // newInputs[i] is either a source subview result or a scalar value.
      SmallVector<Value> newInputs;
      bufferization::MaterializeInDestinationOp mat;
      tensor::ExtractSliceOp slice;
    };
    SmallVector<ClampMatch, 4> matches;

    moduleOp.walk([&](linalg::GenericOp genericOp) {
      if (genericOp->getNumResults() != 1 || !genericOp->hasOneUse() ||
          genericOp.getNumLoops() != 1 && genericOp.getNumLoops() != 2 ||
          !genericOp.isAllParallelLoops() ||
          genericOp.getOutputs().size() != 1 ||
          genericOp.payloadUsesValueFromOperand(
              genericOp.getDpsInitOperand(0)) ||
          !genericOp.getIndexingMapsArray().back().isIdentity())
        return;

      Value result = genericOp.getResult(0);
      auto slice = dyn_cast<tensor::ExtractSliceOp>(*result.getUsers().begin());
      if (slice) {
        if (!slice->hasOneUse() || !slice.hasZeroOffset() ||
            !slice.hasUnitStride())
          return;
        result = slice.getResult();
      }
      auto mat = dyn_cast<bufferization::MaterializeInDestinationOp>(
          *result.getUsers().begin());
      if (!mat || mat.getSource() != result)
        return;
      auto dst = mat.getDest().getDefiningOp<memref::SubViewOp>();
      if (!dst || (slice && slice.getMixedSizes() != dst.getMixedSizes()))
        return;

      ClampMatch m;
      m.genericOp = genericOp;
      m.mat = mat;
      m.slice = slice;
      for (auto [in, map] :
           llvm::zip(genericOp.getInputs(), genericOp.getIndexingMapsArray())) {
        if (!isa<RankedTensorType>(in.getType())) {
          // Scalar passthrough (e.g. the f32 zero of maximumf).
          m.newInputs.push_back(in);
          continue;
        }
        if (!map.isIdentity())
          return;
        auto tt = in.getDefiningOp<bufferization::ToTensorOp>();
        if (!tt || !llvm::all_of(tt->getUsers(), [&](Operation *user) {
              return user == genericOp;
            }))
          return;
        auto allocOp = tt.getBuffer().getDefiningOp<memref::AllocOp>();
        if (!allocOp)
          return;
        ScratchInput scratch{tt, {}, {}, {}};
        for (Operation *user : allocOp->getUsers()) {
          if (user == tt)
            continue;
          if (auto fill = dyn_cast<linalg::FillOp>(user)) {
            scratch.fills.push_back(fill);
            continue;
          }
          auto target = dyn_cast<memref::SubViewOp>(user);
          if (scratch.target || !target || !target->hasOneUse() ||
              !target.hasZeroOffset() || !target.hasUnitStride())
            return;
          auto copy = dyn_cast<memref::CopyOp>(*target->getUsers().begin());
          if (!copy || copy.getTarget() != target)
            return;
          scratch.target = target;
          scratch.copy = copy;
        }
        if (!scratch.copy)
          return;
        auto src = scratch.copy.getSource().getDefiningOp<memref::SubViewOp>();
        if (!src || src.getMixedSizes() != dst.getMixedSizes() ||
            scratch.target.getMixedSizes() != dst.getMixedSizes())
          return;
        m.newInputs.push_back(src);
        if (llvm::none_of(m.scratch, [&](const ScratchInput &other) {
              return other.tensor == tt;
            }))
          m.scratch.push_back(std::move(scratch));
      }
      if (!m.scratch.empty())
        matches.push_back(std::move(m));
    });

    // Rewrite all collected matches outside the walk.
    for (auto &m : matches) {

      OpBuilder b(m.mat);

      auto newOp = linalg::GenericOp::create(
          b, m.genericOp.getLoc(), TypeRange{}, m.newInputs,
          ValueRange{m.mat.getDest()}, m.genericOp.getIndexingMapsAttr(),
          m.genericOp.getIteratorTypes(), m.genericOp.getDocAttr(),
          m.genericOp.getLibraryCallAttr());
      IRMapping mapping;
      m.genericOp.getRegion().cloneInto(&newOp.getRegion(), mapping);

      m.mat.erase();
      if (m.slice)
        m.slice.erase();
      m.genericOp.erase();

      for (auto &scratch : m.scratch) {
        auto alloc =
            scratch.tensor.getBuffer().getDefiningOp<memref::AllocOp>();
        scratch.tensor.erase();
        scratch.copy.erase();
        scratch.target.erase();
        for (auto fill : scratch.fills)
          fill.erase();
        alloc.erase();
      }
    }

    RewritePatternSet cleanupPatterns(&getContext());
    cleanupPatterns.add<ReifyMemrefUnrealizedCast>(&getContext());
    if (failed(applyPatternsGreedily(moduleOp, std::move(cleanupPatterns)))) {
      signalPassFailure();
    }

    // Change the second input of linalg powop to a scalar
    bool PowTensorToScalar = true;
    if (PowTensorToScalar) {
      SmallVector<linalg::PowFOp> targetOps;
      moduleOp.walk([&](linalg::PowFOp powfOp) {
        // Check if the second operand is a bufferization.to_tensor result
        if (auto toTensor = powfOp.getInputs()[1]
                                .getDefiningOp<bufferization::ToTensorOp>()) {
          // Verify the memref comes from an alloc operation with shape [1]
          if (auto alloc =
                  toTensor.getBuffer().getDefiningOp<memref::AllocOp>()) {
            if (alloc.getType().getShape() == ArrayRef<int64_t>{1}) {
              targetOps.push_back(powfOp);
            }
          }
        }
      });
      for (auto powfOp : targetOps) {
        OpBuilder builder(powfOp);
        auto toTensor =
            powfOp.getInputs()[1].getDefiningOp<bufferization::ToTensorOp>();
        Value memref = toTensor.getBuffer();

        // Create load operation to get the scalar value
        Value loaded =
            memref::LoadOp::create(builder, toTensor.getLoc(), memref,
                                   ValueRange{arith::ConstantIndexOp::create(
                                       builder, toTensor.getLoc(), 0)});

        // Prepare new input list:
        // - Keep first input unchanged
        // - Replace second input with loaded scalar
        SmallVector<Value> newInputs = {powfOp.getInputs()[0], loaded};

        auto newPowf = linalg::PowFOp::create(builder, powfOp.getLoc(),
                                              powfOp.getResultTypes(),
                                              newInputs, powfOp.getOutputs());

        powfOp.getResult(0).replaceAllUsesWith(newPowf.getResult(0));

        powfOp.erase();

        if (toTensor.use_empty()) {
          toTensor.erase();
          if (auto alloc = memref.getDefiningOp<memref::AllocOp>()) {
            if (alloc.use_empty()) {
              alloc.erase();
            }
          }
        }
      }
    }
  }
};
} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
triton::createStructuredToMemrefPass() {
  return std::make_unique<StructuredToMemrefPass>();
}
