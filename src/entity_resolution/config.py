"""Environment-driven settings (12-factor). No pydantic-settings dependency needed."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _f(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _i(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _b(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class BlockingSettings:
    threshold: float = 0.55
    num_perm: int = 64
    num_bands: int = 16
    shingle_size: int = 3
    canopy_cosine: float = 0.35


@dataclass
class MatchSettings:
    threshold: float = 0.5
    l2: float = 0.001
    learning_rate: float = 0.2
    epochs: int = 400


@dataclass
class ReviewSettings:
    budget: int = 500
    calibration_set_size: int = 300


@dataclass
class DriftSettings:
    psi_alert: float = 0.25
    ks_alpha: float = 0.05
    window_size: int = 1000


@dataclass
class Settings:
    env: str = "local"
    data_root: str = "./data"
    artifact_dir: str = "./artifacts"
    log_level: str = "INFO"
    redis_url: str = "redis://localhost:6379/0"
    aws_enabled: bool = False
    aws_region: str = "us-east-1"
    aws_s3_bucket: str = ""
    aws_sqs_queue_url: str = ""
    blocking: BlockingSettings = field(default_factory=BlockingSettings)
    match: MatchSettings = field(default_factory=MatchSettings)
    review: ReviewSettings = field(default_factory=ReviewSettings)
    drift: DriftSettings = field(default_factory=DriftSettings)

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            env=os.getenv("ER_ENV", "local"),
            data_root=os.getenv("DATA_ROOT", "./data"),
            artifact_dir=os.getenv("ARTIFACT_DIR", "./artifacts"),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
            aws_enabled=_b("ER_ENABLE_AWS", False),
            aws_region=os.getenv("AWS_REGION", "us-east-1"),
            aws_s3_bucket=os.getenv("AWS_S3_BUCKET", ""),
            aws_sqs_queue_url=os.getenv("AWS_SQS_QUEUE_URL", ""),
            blocking=BlockingSettings(
                threshold=_f("BLOCKING_THRESHOLD", 0.55),
                num_perm=_i("BLOCKING_NUM_PERM", 64),
                shingle_size=_i("BLOCKING_SHINGLE_SIZE", 3),
                canopy_cosine=_f("CANOPY_COSINE", 0.35),
            ),
            match=MatchSettings(
                threshold=_f("MATCH_THRESHOLD", 0.5),
                l2=_f("MATCH_L2", 0.001),
                learning_rate=_f("MATCH_LEARNING_RATE", 0.2),
                epochs=_i("MATCH_EPOCHS", 400),
            ),
            review=ReviewSettings(
                budget=_i("REVIEW_BUDGET", 500),
                calibration_set_size=_i("CALIBRATION_SET_SIZE", 300),
            ),
            drift=DriftSettings(
                psi_alert=_f("DRIFT_PSI_ALERT", 0.25),
                ks_alpha=_f("DRIFT_KS_ALPHA", 0.05),
                window_size=_i("DRIFT_WINDOW_SIZE", 1000),
            ),
        )
