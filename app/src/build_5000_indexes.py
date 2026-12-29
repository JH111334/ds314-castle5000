"""Dùng chung bộ tạo chỉ mục cho CLI và ứng dụng."""

from index_records import (
    SPLADE_MODEL_ID as SPLADE_MODEL_ID,
    SPLADE_REVISION as SPLADE_REVISION,
    BGE_MODEL_ID as BGE_MODEL_ID,
    BGE_REVISION as BGE_REVISION,
    tokenize_en as tokenize_en,
    tokenize_bm25 as tokenize_bm25,
    BgeVectorsPayload as BgeVectorsPayload,
    IndexManifest5000 as IndexManifest5000,
    format_people_identity_text as format_people_identity_text,
    _file_sha256 as _file_sha256,
    resolve_index_asset as resolve_index_asset,
    format_hoi_sg_text as format_hoi_sg_text,
    load_5000_caption_records as load_5000_caption_records,
    pack_bge_vectors_json as pack_bge_vectors_json,
    unpack_bge_vectors_json as unpack_bge_vectors_json,
)
from index_build import (
    build_bm25_5000 as build_bm25_5000,
    build_splade_5000 as build_splade_5000,
    build_bge_m3_5000 as build_bge_m3_5000,
    BM25CaptionIndex5000 as BM25CaptionIndex5000,
    SpladeCaptionIndex5000 as SpladeCaptionIndex5000,
    BGEM3CaptionIndex5000 as BGEM3CaptionIndex5000,
    main as main,
)


if __name__ == "__main__":
    main()
