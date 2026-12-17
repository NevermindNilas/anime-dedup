"""Quality tiers of the benchmark encodes."""
YT = {"137": ("avc", 1080), "248": ("vp9", 1080), "399": ("av1", 1080), "136": ("avc", 720), "247": ("vp9", 720), "398": ("av1", 720),
      "135": ("avc", 480), "244": ("vp9", 480), "397": ("av1", 480), "134": ("avc", 360), "243": ("vp9", 360), "396": ("av1", 360)}
TIER = {
    "clean": ["re_clean_x264_crf14", "re_clean_dither_x264_crf16"],
    "high": ["137", "248", "399", "re_x264_1080_crf18"],
    "medium": ["136", "247", "398", "re_x264_1080_crf26", "re_x265_1080_crf30"],
    "low": ["135", "244", "397", "re_x264_720_crf30", "re_svtav1_720_crf45"],
    "verylow": ["134", "243", "396", "re_x264_480_crf34"],
}
ENC2TIER = {e: t for t, es in TIER.items() for e in es}
