// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! Standalone non-Python Rust host verifier for Sleek DSL exported kernel objects.

pub mod cuda;
pub mod header;
pub mod host;
pub mod json;
pub mod manifest;

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::header::{FieldType, parse_header};
    use crate::manifest::{ContractError, Manifest, TensorDesc};

    const SAMPLE_BF16_HEADER: &str = r#"
typedef struct {
    void *data;
    int32_t dynamic_shapes[3];
    int64_t dynamic_strides[2];
} bf16_gemm_Tensor_a_t;

typedef struct {
    void *data;
    int32_t dynamic_shapes[3];
    int64_t dynamic_strides[2];
} bf16_gemm_Tensor_b_t;

typedef struct {
    void *data;
    int32_t dynamic_shapes[3];
    int64_t dynamic_strides[2];
} bf16_gemm_Tensor_c_t;

void _mlir_bf16_gemm_cuda_init(void **);
void _mlir_bf16_gemm_cuda_load_to_device(void **);
void _mlir_bf16_gemm__mlir_ciface_entry_sym(void **args, int32_t num_args);
static inline int32_t cute_dsl_bf16_gemm_wrapper(bf16_gemm_Kernel_Module_t *module, bf16_gemm_Tensor_a_t *a, bf16_gemm_Tensor_b_t *b, bf16_gemm_Tensor_c_t *c, int32_t max_active_clusters, cudaStream_t stream) {
    return 0;
}
"#;

    const SAMPLE_BF16_MANIFEST: &str = r#"{
  "manifest_schema": 8,
  "program": "bf16_gemm",
  "family": "gemm",
  "arguments": [
    {"name": "a", "kind": "data", "role": "input", "dtype": "bfloat16", "element_bits": 16, "dims": ["M", "K"], "contiguous": "K"},
    {"name": "b", "kind": "data", "role": "input", "dtype": "bfloat16", "element_bits": 16, "dims": ["N", "K"], "contiguous": "K"},
    {"name": "c", "kind": "data", "role": "output", "dtype": "bfloat16", "element_bits": 16, "dims": ["M", "N"], "contiguous": "N"}
  ],
  "extents": [
    {"dim": "M", "gemm_dim": "M", "multiple": 1, "why": "any extent"},
    {"dim": "N", "gemm_dim": "N", "multiple": 8, "why": "TMA 16B rows"},
    {"dim": "K", "gemm_dim": "K", "multiple": 8, "why": "TMA 16B rows"}
  ],
  "launch_arguments": [
    {"name": "max_active_clusters", "type": "int32"},
    {"name": "stream", "type": "cudaStream_t"}
  ]
}"#;

    fn valid_args(m: i64, n: i64, k: i64) -> BTreeMap<String, TensorDesc> {
        let mut map = BTreeMap::new();
        map.insert(
            "a".into(),
            TensorDesc {
                data_ptr: 0x10000,
                byte_len: (m * k * 2) as usize,
                dtype: "bfloat16".into(),
                itemsize: 2,
                shape: vec![m, k],
                strides: vec![k, 1],
            },
        );
        map.insert(
            "b".into(),
            TensorDesc {
                data_ptr: 0x200000,
                byte_len: (n * k * 2) as usize,
                dtype: "bfloat16".into(),
                itemsize: 2,
                shape: vec![n, k],
                strides: vec![k, 1],
            },
        );
        map.insert(
            "c".into(),
            TensorDesc {
                data_ptr: 0x400000,
                byte_len: (m * n * 2) as usize,
                dtype: "bfloat16".into(),
                itemsize: 2,
                shape: vec![m, n],
                strides: vec![n, 1],
            },
        );
        map
    }

    #[test]
    fn test_parse_header_extracts_symbols_structs_and_params() {
        let h = parse_header(SAMPLE_BF16_HEADER).expect("header parses");
        assert_eq!(h.init_symbol, "_mlir_bf16_gemm_cuda_init");
        assert_eq!(h.load_symbol, "_mlir_bf16_gemm_cuda_load_to_device");
        assert_eq!(h.entry_symbol, "_mlir_bf16_gemm__mlir_ciface_entry_sym");
        assert_eq!(h.structs.len(), 3);
        let fa = &h.structs["bf16_gemm_Tensor_a_t"];
        assert_eq!(fa.len(), 3);
        assert_eq!(fa[0].ty, FieldType::VoidPtr);
        assert_eq!(fa[1].count, 3);
        assert_eq!(fa[2].count, 2);
        assert_eq!(h.params[0].name, "a");
        assert_eq!(h.params[2].name, "c");
        assert_eq!(h.params[3].name, "max_active_clusters");
    }

    #[test]
    fn test_manifest_accepts_valid_and_odd_m() {
        let man = Manifest::from_json_str(SAMPLE_BF16_MANIFEST).expect("manifest parses");
        let args = valid_args(37, 64, 128);
        let (dims, leads) = man.check_arguments(&args).expect("valid args accepted");
        assert_eq!(dims["M"], 37);
        assert_eq!(dims["N"], 64);
        assert_eq!(dims["K"], 128);
        assert_eq!(leads.len(), 3);
    }

    #[test]
    fn test_manifest_refuses_unknown_schema() {
        let bad = SAMPLE_BF16_MANIFEST.replace("\"manifest_schema\": 8", "\"manifest_schema\": 99");
        let err = Manifest::from_json_str(&bad).unwrap_err();
        assert!(matches!(err, ContractError::Manifest(_)));
    }

    #[test]
    fn test_manifest_refuses_bad_extents() {
        let man = Manifest::from_json_str(SAMPLE_BF16_MANIFEST).unwrap();
        let err = man.check_arguments(&valid_args(32, 65, 64)).unwrap_err();
        assert!(matches!(err, ContractError::Extent(_)), "got {err}");
    }

    #[test]
    fn test_manifest_refuses_misaligned_pointer() {
        let man = Manifest::from_json_str(SAMPLE_BF16_MANIFEST).unwrap();
        let mut args = valid_args(32, 64, 64);
        args.get_mut("a").unwrap().data_ptr = 0x10002; // 2-byte aligned, not 16-byte
        let err = man.check_arguments(&args).unwrap_err();
        assert!(matches!(err, ContractError::Argument(_)), "got {err}");
    }

    #[test]
    fn test_manifest_refuses_non_unit_contiguous_stride() {
        let man = Manifest::from_json_str(SAMPLE_BF16_MANIFEST).unwrap();
        let mut args = valid_args(32, 64, 64);
        args.get_mut("a").unwrap().strides = vec![1, 32]; // column-major instead of K-contiguous
        let err = man.check_arguments(&args).unwrap_err();
        assert!(matches!(err, ContractError::Argument(_)), "got {err}");
    }

    #[test]
    fn test_manifest_refuses_illegal_output_aliasing() {
        let man = Manifest::from_json_str(SAMPLE_BF16_MANIFEST).unwrap();
        let mut args = valid_args(32, 64, 64);
        args.get_mut("c").unwrap().data_ptr = args["a"].data_ptr;
        let err = man.check_arguments(&args).unwrap_err();
        assert!(matches!(err, ContractError::Alias(_)), "got {err}");
    }
}
