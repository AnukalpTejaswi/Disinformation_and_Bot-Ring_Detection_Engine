import uuid
import enum
from sqlalchemy import (
    Column, String, Text, Integer, BigInteger, Boolean,
    Numeric, DateTime, Enum, ForeignKey
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.sql import func
from pgvector.sqlalchemy import Vector
from app.database import Base


# ---------- Users ----------
class UserRole(str, enum.Enum):
    researcher = "researcher"
    admin = "admin"

class User(Base):
    __tablename__ = "users"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name = Column(String, nullable=False)
    email = Column(String, unique=True, nullable=False)
    password_hash = Column(String, nullable=False)
    role = Column(Enum(UserRole), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


# ---------- DataSources ----------
class SourceStatus(str, enum.Enum):
    active = "active"
    rate_limited = "rate_limited"
    offline = "offline"

class DataSource(Base):
    __tablename__ = "data_sources"

    id = Column(Integer, primary_key=True, autoincrement=True)
    platform_name = Column(String, unique=True, nullable=False)
    api_endpoint = Column(String, nullable=False)
    status = Column(Enum(SourceStatus), nullable=False, default=SourceStatus.active)
    last_polled = Column(DateTime(timezone=True))


# ---------- RawPosts ----------
class RawPost(Base):
    __tablename__ = "raw_posts"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    source_id = Column(Integer, ForeignKey("data_sources.id"), nullable=False)
    external_author_id = Column(String, nullable=False)
    raw_content = Column(Text, nullable=False)
    cleaned_content = Column(Text)
    post_url = Column(String)
    published_at = Column(DateTime(timezone=True), nullable=False)
    ingested_at = Column(DateTime(timezone=True), server_default=func.now())


# ---------- PostEmbeddings ----------
class PostEmbedding(Base):
    __tablename__ = "post_embeddings"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    post_id = Column(BigInteger, ForeignKey("raw_posts.id"), unique=True, nullable=False)
    embedding = Column(Vector(384), nullable=False)
    model_version = Column(String, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


# ---------- ThreatClusters ----------
class ThreatLevel(str, enum.Enum):
    low = "low"
    medium = "medium"
    high = "high"
    critical = "critical"

class ThreatCluster(Base):
    __tablename__ = "threat_clusters"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    cluster_name = Column(String, nullable=False)
    threat_level = Column(Enum(ThreatLevel), nullable=False)
    primary_narrative = Column(Text)
    detected_at = Column(DateTime(timezone=True), server_default=func.now())
    is_active = Column(Boolean, default=True, nullable=False)


# ---------- ClusterMembers ----------
class ClusterMember(Base):
    __tablename__ = "cluster_members"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    cluster_id = Column(UUID(as_uuid=True), ForeignKey("threat_clusters.id"), nullable=False)
    post_id = Column(BigInteger, ForeignKey("raw_posts.id"), nullable=False)
    similarity_score = Column(Numeric, nullable=False)
    added_at = Column(DateTime(timezone=True), server_default=func.now())


# ---------- PerformanceMetrics ----------
class PerformanceMetric(Base):
    __tablename__ = "performance_metrics"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    query_type = Column(String, nullable=False)
    execution_time_ms = Column(Numeric, nullable=False)
    total_vectors_searched = Column(Integer, nullable=False)
    timestamp = Column(DateTime(timezone=True), server_default=func.now())

## ---------- PostGroundTruth ----------
class PostGroundTruth(Base):
    __tablename__ = "post_ground_truth"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    post_id = Column(BigInteger, ForeignKey("raw_posts.id"), unique=True, nullable=False)
    group_name = Column(String, nullable=False)   # 'background', 'ring', 'decoy_coincidental', 'decoy_busy_organic', 'decoy_heavy_poster'
    welfake_label = Column(Integer, nullable=True)  # 0 = real, 1 = fake; NULL for generated posts