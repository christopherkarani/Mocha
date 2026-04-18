import Foundation

/// Typed names for decode-time features.
///
/// This keeps feature naming out of the future CoreML execution loop so the
/// provider implementation can be swapped without touching decode orchestration.
public enum DecodeFeatureKey: String, CaseIterable, Sendable {
    case hiddenStates = "hidden_states"
    case perLayerRaw = "per_layer_raw"
    case causalMaskFull = "causal_mask_full"
    case causalMaskSliding = "causal_mask_sliding"
    case updateMask = "update_mask"
    case cosSliding = "cos_s"
    case sinSliding = "sin_s"
    case cosFull = "cos_f"
    case sinFull = "sin_f"
}
