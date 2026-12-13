"""Pinned identities and source rows for the official AudioLLM evaluation."""
from pathlib import Path


DATASET = "mistralai/mmlu_speech"
DATA_REVISION = "caaed083a6ce7375f92cd51ecb33bed1e68457eb"
CATEGORY = "high_school_psychology"
CHECKPOINT = "malex26/dls-course-model"
CHECKPOINT_REVISION = "8772fc0f5ddfca77701d42f2e05739a500427d6c"
CHECKPOINT_SHA256 = "10fcfc68a97c8bda4bd244652591198dd7f8c44b025789b0a6bbc0ed0398e785"
WHISPER_REVISION = "abdf7c39ab9d0397620ccaea8974cc764cd0953e"
QWEN_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
PROTOCOL = "whisper-30s-next-token-abcd-v1"
CATEGORY_SHARD_ROWS = {
    "test-00017-of-00050.parquet": 124,
    "test-00018-of-00050.parquet": 285,
    "test-00019-of-00050.parquet": 141,
}


def psychology_rows():
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    prefix = f"datasets/{DATASET}@{DATA_REVISION}/data"
    for name in CATEGORY_SHARD_ROWS:
        shard = f"{prefix}/{name}"
        with fs.open(shard, "rb", cache_type="none") as source:
            parquet = pq.ParquetFile(source)
            category_column = parquet.schema.names.index("category")
            for group_id in range(parquet.num_row_groups):
                group = parquet.metadata.row_group(group_id)
                stats = group.column(category_column).statistics
                if stats and stats.has_min_max and not stats.min <= CATEGORY <= stats.max:
                    continue
                categories = parquet.read_row_group(group_id, columns=["category"])
                indices = {i for i, value in enumerate(categories["category"].to_pylist()) if value == CATEGORY}
                if not indices:
                    continue
                offset = 0
                for batch in parquet.iter_batches(batch_size=8, row_groups=[group_id], columns=["answer", "audio"]):
                    for index, row in enumerate(batch.to_pylist(), start=offset):
                        if index in indices:
                            yield Path(shard).name, group_id, index, row["answer"], row["audio"]
                    offset += batch.num_rows
