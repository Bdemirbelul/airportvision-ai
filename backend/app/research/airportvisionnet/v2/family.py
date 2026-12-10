"""Configurable AirportVisionNet capacity family.

The library default remains the qualified Nano detector. Named variants are
research configurations. Instantiating them does not train them and does not
change ``AirportVisionNetV2()``.
"""

from __future__ import annotations

from app.research.airportvisionnet.v2.model import AirportVisionNetV2, AirportVisionNetV2Config

NANO_PARAMETERS = 822_407
INPUT = 640
STRIDES = (8, 16, 32)


def nano_config() -> AirportVisionNetV2Config:
    return AirportVisionNetV2Config()


def small_config() -> AirportVisionNetV2Config:
    """S1+S2 blend near two million parameters. Queries and input stay 64 and 640."""
    return AirportVisionNetV2Config(
        stem_channels=32,
        stage_channels=(64, 96, 160),
        residual_depth=1,
        fused_channels=64,
        decoder_dim=192,
        decoder_heads=4,
        decoder_layers=2,
        decoder_ffn=384,
        queries=64,
    )


def medium_config() -> AirportVisionNetV2Config:
    """Wider encoder and decoder near five million parameters."""
    return AirportVisionNetV2Config(
        stem_channels=48,
        stage_channels=(96, 160, 256),
        residual_depth=1,
        fused_channels=96,
        decoder_dim=256,
        decoder_heads=8,
        decoder_layers=3,
        decoder_ffn=512,
        queries=64,
    )


def s1_classifier_small() -> AirportVisionNetV2Config:
    """Wider decoder hidden state. Encoder stays Nano."""
    return AirportVisionNetV2Config(decoder_dim=256, decoder_ffn=512, decoder_layers=2)


def s2_visual_small() -> AirportVisionNetV2Config:
    """Wider fused visual tokens. Decoder stays Nano."""
    return AirportVisionNetV2Config(
        stem_channels=32,
        stage_channels=(64, 128, 192),
        residual_depth=2,
        fused_channels=64,
    )


FAMILY = {
    "nano": nano_config,
    "small": small_config,
    "medium": medium_config,
    "s1-classifier-small": s1_classifier_small,
    "s2-visual-small": s2_visual_small,
}


def build(name: str = "nano") -> AirportVisionNetV2:
    if name not in FAMILY:
        raise KeyError(f"Unknown family member {name}.")
    return AirportVisionNetV2(FAMILY[name]())


def component_counts(model: AirportVisionNetV2) -> dict[str, int]:
    buckets = {
        "encoderBackbone": 0,
        "featurePyramid": 0,
        "tokenProjection": 0,
        "scaleEmbed": 0,
        "queryEmbed": 0,
        "decoderLayers": 0,
        "classHead": 0,
        "boxHead": 0,
        "other": 0,
    }
    for name, parameter in model.named_parameters():
        count = int(parameter.numel())
        if name.startswith("encoder.pyramid"):
            buckets["featurePyramid"] += count
        elif name.startswith("encoder."):
            buckets["encoderBackbone"] += count
        elif name.startswith("decoder.project"):
            buckets["tokenProjection"] += count
        elif name.startswith("decoder.scale_embed"):
            buckets["scaleEmbed"] += count
        elif name.startswith("decoder.query_embed"):
            buckets["queryEmbed"] += count
        elif name.startswith("decoder.layers") or name.startswith("decoder.final_norm"):
            buckets["decoderLayers"] += count
        elif name.startswith("decoder.class_head"):
            buckets["classHead"] += count
        elif name.startswith("decoder.box_head"):
            buckets["boxHead"] += count
        else:
            buckets["other"] += count
    buckets["total"] = sum(value for key, value in buckets.items() if key != "total")
    return buckets


def token_count(size: int = INPUT) -> int:
    return sum((size // stride) ** 2 for stride in STRIDES)


def mac_estimate(config: AirportVisionNetV2Config, *, size: int = INPUT) -> dict[str, float]:
    """Order-of-magnitude multiply-accumulates for one 640 image. Not a profiler."""
    tokens = token_count(size)
    queries = config.queries
    dim = config.decoder_dim
    layers = config.decoder_layers
    ffn = config.decoder_ffn
    fused = config.fused_channels
    # Attention: QK and AV for self (Q×Q) and cross (Q×T), plus the four projections.
    self_mac = layers * (4 * queries * queries * dim + 4 * queries * dim * dim)
    cross_mac = layers * (4 * queries * tokens * dim + 2 * queries * dim * dim + 2 * tokens * dim * dim)
    ffn_mac = layers * (2 * queries * dim * ffn)
    project_mac = 0.0
    for stride in STRIDES:
        height = size // stride
        project_mac += fused * dim * height * height
    class_mac = queries * dim * (config.classes + 1)
    box_mac = queries * dim * dim + queries * dim * 4
    decoder = self_mac + cross_mac + ffn_mac + project_mac + class_mac + box_mac
    # Encoder 3×3 convolutions, ignoring residual depth beyond a one-block lower bound.
    stem = 3 * config.stem_channels * 9 * (size // 2) ** 2
    stage = 0.0
    channels = [config.stem_channels, *config.stage_channels]
    spatial = size // 4
    for incoming, outgoing in zip(channels, channels[1:]):
        spatial = spatial // 2
        stage += incoming * outgoing * 9 * spatial * spatial
        stage += config.residual_depth * 2 * outgoing * outgoing * 9 * spatial * spatial
    pyramid = 0.0
    spatial = size // 4
    for incoming in (config.stem_channels, *config.stage_channels):
        pyramid += incoming * fused * spatial * spatial
        pyramid += fused * fused * 9 * spatial * spatial
        spatial = spatial // 2
    encoder = stem + stage + pyramid
    return {
        "tokens": float(tokens),
        "queries": float(queries),
        "decoderMac": float(decoder),
        "encoderMac": float(encoder),
        "totalMac": float(decoder + encoder),
        "fp32Bytes": float(AirportVisionNetV2(config).parameter_count() * 4),
        "attentionActivationBytesFp16": float(layers * 4 * queries * tokens * 2),
    }


def family_report() -> dict[str, object]:
    rows = {}
    for name, factory in FAMILY.items():
        config = factory()
        model = AirportVisionNetV2(config)
        rows[name] = {
            "parameters": model.parameter_count(),
            "components": component_counts(model),
            "mac": mac_estimate(config),
            "queries": config.queries,
            "decoderDim": config.decoder_dim,
            "decoderLayers": config.decoder_layers,
            "fusedChannels": config.fused_channels,
            "stageChannels": list(config.stage_channels),
        }
    return rows
