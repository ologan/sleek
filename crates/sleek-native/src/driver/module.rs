// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! CUDA module loading, parameter layout introspection, kernel launches, and cluster occupancy probes.

use super::context::{attribute, bind};
use super::{CuError, Res, Stream, check, cu};
use std::collections::HashMap;
use std::ffi::{CStr, c_void};
use std::sync::{Mutex, OnceLock};

pub fn module_load_data(image: &[u8]) -> Res<u64> {
    bind()?;
    let mut m: cu::CUmodule = std::ptr::null_mut();
    check(
        unsafe { cu::cuModuleLoadData(&mut m, image.as_ptr() as *const c_void) },
        "cuModuleLoadData",
    )?;
    Ok(m as u64)
}

pub fn module_unload(module: u64) -> Res<()> {
    if module == 0 {
        return Ok(());
    }
    clear_func_smem_cache();
    check(unsafe { cu::cuModuleUnload(module as cu::CUmodule) }, "cuModuleUnload")
}

pub fn module_get_function(module: u64, name: &CStr) -> Res<u64> {
    bind()?;
    let mut f: cu::CUfunction = std::ptr::null_mut();
    check(
        unsafe { cu::cuModuleGetFunction(&mut f, module as cu::CUmodule, name.as_ptr()) },
        "cuModuleGetFunction",
    )?;
    Ok(f as u64)
}

pub fn func_param_layout(func: u64) -> Res<Vec<(usize, usize)>> {
    bind()?;
    let mut out = Vec::new();
    let mut idx = 0usize;
    loop {
        let mut off = 0usize;
        let mut sz = 0usize;
        let r = unsafe { cu::cuFuncGetParamInfo(func as cu::CUfunction, idx, &mut off, &mut sz) };
        if r == cu::CUDA_ERROR_INVALID_VALUE {
            break;
        }
        check(r, "cuFuncGetParamInfo")?;
        out.push((off, sz));
        idx += 1;
    }
    Ok(out)
}

pub(super) fn kernel_param_layout(kern: u64) -> Res<Vec<(usize, usize)>> {
    bind()?;
    let mut out = Vec::new();
    let mut idx = 0usize;
    loop {
        let mut off = 0usize;
        let mut sz = 0usize;
        let r = unsafe { cu::cuKernelGetParamInfo(kern as cu::CUkernel, idx, &mut off, &mut sz) };
        if r == cu::CUDA_ERROR_INVALID_VALUE {
            break;
        }
        check(r, "cuKernelGetParamInfo")?;
        out.push((off, sz));
        idx += 1;
    }
    Ok(out)
}

static FUNC_MAX_SMEM: OnceLock<Mutex<HashMap<u64, u32>>> = OnceLock::new();

fn clear_func_smem_cache() {
    if let Some(m) = FUNC_MAX_SMEM.get() {
        m.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

/// Pure monotonic high-water helper: returns `true` iff `smem` exceeds the highest dynamic
/// shared memory previously configured for `func` (and updates the recorded high-water mark
/// only after the caller confirms configuration succeeded).
pub(crate) fn needs_smem_attr_update(cache: &HashMap<u64, u32>, func: u64, smem: u32) -> bool {
    smem > 48 * 1024 && cache.get(&func).copied().unwrap_or(48 * 1024) < smem
}

/// Validate cluster dimensions and grid divisibility for `launch_kernel_bytes`.
pub(crate) fn validate_cluster_launch(grid: [u32; 3], cluster: [u32; 3]) -> Result<u32, &'static str> {
    let [cx, cy, cz] = cluster;
    if cx == 0 || cy == 0 || cz == 0 {
        return Err("cluster dimensions must each be >= 1");
    }
    let ctas = cx
        .checked_mul(cy)
        .and_then(|v| v.checked_mul(cz))
        .ok_or("cluster volume overflows u32")?;
    if ctas > 16 {
        return Err("cluster volume cx * cy * cz must be <= 16");
    }
    if grid[0] % cx != 0 || grid[1] % cy != 0 || grid[2] % cz != 0 {
        return Err("grid dimensions must be divisible by cluster dimensions");
    }
    Ok(ctas)
}

#[allow(clippy::too_many_arguments)]
pub fn launch_kernel_bytes(
    func: u64,
    grid: [u32; 3],
    block: [u32; 3],
    smem: u32,
    stream: Stream,
    params: &[Vec<u8>],
    pdl: bool,
    cluster: Option<[u32; 3]>,
) -> Res<()> {
    let cluster_ctas = match cluster {
        Some(c) => Some((c, validate_cluster_launch(grid, c).map_err(CuError::invalid_value)?)),
        None => None,
    };
    bind()?;
    if smem > 48 * 1024 {
        let smem_cache = FUNC_MAX_SMEM.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = smem_cache.lock().unwrap_or_else(|e| e.into_inner());
        if needs_smem_attr_update(&guard, func, smem) {
            let smem_i32 = i32::try_from(smem)
                .map_err(|_| CuError::invalid_value("sharedMemBytes exceeds i32::MAX for cuFuncSetAttribute"))?;
            let max_optin = attribute(cu::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)?;
            if max_optin <= 0 || smem_i32 > max_optin {
                return Err(CuError::invalid_value(
                    "sharedMemBytes exceeds CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN",
                ));
            }
            check(
                unsafe {
                    cu::cuFuncSetAttribute(
                        func as cu::CUfunction,
                        cu::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        smem_i32,
                    )
                },
                "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
            )?;
            guard.insert(func, smem);
        }
    }
    let active_cluster = cluster_ctas.filter(|&(_, ctas)| ctas > 1);
    if let Some((_, ctas)) = active_cluster
        && ctas > 8
    {
        check(
            unsafe {
                cu::cuFuncSetAttribute(
                    func as cu::CUfunction,
                    cu::CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED,
                    1,
                )
            },
            "cuFuncSetAttribute(NON_PORTABLE_CLUSTER_SIZE_ALLOWED)",
        )?;
    }
    let mut ptrs: Vec<*mut c_void> = params.iter().map(|b| b.as_ptr() as *mut c_void).collect();
    let kp = if ptrs.is_empty() {
        std::ptr::null_mut()
    } else {
        ptrs.as_mut_ptr()
    };
    if pdl || active_cluster.is_some() {
        let empty_attr = cu::CUlaunchAttribute {
            id: 0,
            pad: [0; 4],
            value: cu::CUstreamAttrValue { pad: [0; 64] },
        };
        let mut attrs = [empty_attr; 2];
        let mut num_attrs: usize = 0;
        if pdl {
            attrs[num_attrs].id = cu::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
            attrs[num_attrs].value.programmaticStreamSerializationAllowed = 1;
            num_attrs += 1;
        }
        if let Some(([cx, cy, cz], _)) = active_cluster {
            attrs[num_attrs].id = cu::CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
            attrs[num_attrs].value.clusterDim = cu::CUclusterDim { x: cx, y: cy, z: cz };
            num_attrs += 1;
        }
        let cfg = cu::CUlaunchConfig {
            gridDimX: grid[0],
            gridDimY: grid[1],
            gridDimZ: grid[2],
            blockDimX: block[0],
            blockDimY: block[1],
            blockDimZ: block[2],
            sharedMemBytes: smem,
            hStream: stream as cu::CUstream,
            attrs: attrs.as_mut_ptr(),
            numAttrs: num_attrs as u32,
        };
        let label = match (pdl, active_cluster.is_some()) {
            (true, true) => "cuLaunchKernelEx(PDL+Cluster)",
            (true, false) => "cuLaunchKernelEx(PDL)",
            (false, true) => "cuLaunchKernelEx(Cluster)",
            (false, false) => "cuLaunchKernelEx",
        };
        check(
            unsafe { cu::cuLaunchKernelEx(&cfg, func as cu::CUfunction, kp, std::ptr::null_mut()) },
            label,
        )
    } else {
        check(
            unsafe {
                cu::cuLaunchKernel(
                    func as cu::CUfunction,
                    grid[0],
                    grid[1],
                    grid[2],
                    block[0],
                    block[1],
                    block[2],
                    smem,
                    stream as cu::CUstream,
                    kp,
                    std::ptr::null_mut(),
                )
            },
            "cuLaunchKernel",
        )
    }
}

// ------------------------------------------------------------------------------------------- cluster occupancy

/// Validate arguments for `max_active_clusters` (pure helper for unit tests).
pub(crate) fn validate_cluster_query(cluster_m: u32, cluster_n: u32, threads: u32) -> Result<u32, &'static str> {
    if cluster_m == 0 || cluster_n == 0 {
        return Err("cluster_m and cluster_n must be >= 1");
    }
    let ctas = cluster_m.saturating_mul(cluster_n);
    if ctas > 16 {
        return Err("cluster_m * cluster_n must be <= 16");
    }
    if threads == 0 || threads > 1024 {
        return Err("threads must be in 1..=1024");
    }
    Ok(ctas)
}

struct ClusterProbe {
    _module: usize,
    func: usize,
}

type ClusterQueryKey = (u32, u32, u32, usize);

static CLUSTER_PROBE: OnceLock<Mutex<Option<ClusterProbe>>> = OnceLock::new();
static CLUSTER_CACHE: OnceLock<Mutex<HashMap<ClusterQueryKey, u32>>> = OnceLock::new();

fn cluster_probe_func() -> Res<usize> {
    bind()?;
    let slot = CLUSTER_PROBE.get_or_init(|| Mutex::new(None));
    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(ref p) = *guard {
        return Ok(p.func);
    }
    const PTX: &[u8] =
        b".version 8.0\n.target sm_90\n.address_size 64\n.visible .entry _sleek_cluster_probe() { ret; }\n\0";
    let mut module: cu::CUmodule = std::ptr::null_mut();
    let mut func: cu::CUfunction = std::ptr::null_mut();
    // SAFETY: NUL-terminated PTX text and symbol name; module is retained for process lifetime on success.
    unsafe {
        check(
            cu::cuModuleLoadData(&mut module, PTX.as_ptr() as *const c_void),
            "cuModuleLoadData",
        )?;
        if let Err(e) = check(
            cu::cuModuleGetFunction(&mut func, module, c"_sleek_cluster_probe".as_ptr()),
            "cuModuleGetFunction",
        ) {
            let _ = cu::cuModuleUnload(module);
            return Err(e);
        }
    }
    let func_addr = func as usize;
    *guard = Some(ClusterProbe {
        _module: module as usize,
        func: func_addr,
    });
    Ok(func_addr)
}

/// Hardware GPC-aware maximum concurrent active clusters via `cuOccupancyMaxActiveClusters`.
///
/// When `smem_bytes` is `None`, probes at 1 CTA/SM (`max_smem_optin / 2 + 1024` dynamic SMEM) so the
/// result reflects true hardware GPC-binned cluster capacity for persistent warp-specialized kernels
/// (whose register/TMEM footprint limits occupancy to 1 CTA/SM) regardless of the probe stub's register count.
pub fn max_active_clusters(cluster_m: u32, cluster_n: u32, threads: u32, smem_bytes: Option<usize>) -> Res<u32> {
    let ctas = validate_cluster_query(cluster_m, cluster_n, threads)
        .map_err(|_| CuError::invalid_value("max_active_clusters"))?;
    if cluster_m == 1 && cluster_n == 1 && smem_bytes.is_none() {
        return Ok(attribute(cu::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?.max(1) as u32);
    }
    let key = (cluster_m, cluster_n, threads, smem_bytes.unwrap_or(usize::MAX));
    let cache = CLUSTER_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&cached) = guard.get(&key) {
        return Ok(cached);
    }

    let func = cluster_probe_func()? as cu::CUfunction;
    let max_optin = attribute(cu::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)?.max(0) as usize;
    let dyn_smem = match smem_bytes {
        Some(b) => b,
        None => ((max_optin / 2) + 1024).min(max_optin),
    };
    let non_portable: i32 = if ctas > 8 { 1 } else { 0 };
    let mut attr = cu::CUlaunchAttribute {
        id: cu::CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
        pad: [0; 4],
        value: cu::CUstreamAttrValue { pad: [0; 64] },
    };
    attr.value.clusterDim = cu::CUclusterDim {
        x: cluster_m,
        y: cluster_n,
        z: 1,
    };
    let cfg = cu::CUlaunchConfig {
        gridDimX: cluster_m,
        gridDimY: cluster_n,
        gridDimZ: 1,
        blockDimX: threads,
        blockDimY: 1,
        blockDimZ: 1,
        sharedMemBytes: dyn_smem as u32,
        hStream: std::ptr::null_mut(),
        attrs: &mut attr,
        numAttrs: 1,
    };
    let mut num_clusters: i32 = 0;
    // SAFETY: serialized under `guard`; `func` is a valid retained CUfunction; `cfg` & `attr` live across the call.
    unsafe {
        if dyn_smem > 48 * 1024 {
            check(
                cu::cuFuncSetAttribute(
                    func,
                    cu::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    dyn_smem as i32,
                ),
                "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
            )?;
        }
        check(
            cu::cuFuncSetAttribute(
                func,
                cu::CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED,
                non_portable,
            ),
            "cuFuncSetAttribute(NON_PORTABLE_CLUSTER_SIZE_ALLOWED)",
        )?;
        check(
            cu::cuOccupancyMaxActiveClusters(&mut num_clusters, func, &cfg),
            "cuOccupancyMaxActiveClusters",
        )?;
    }
    let out = num_clusters.max(0) as u32;
    guard.insert(key, out);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{needs_smem_attr_update, validate_cluster_launch, validate_cluster_query};
    use std::collections::HashMap;

    #[test]
    fn monotonic_high_water_smem_attr_cache() {
        let mut cache = HashMap::new();
        let f1 = 0x1000u64;
        let f2 = 0x2000u64;
        // <= 48 KiB never requires opt-in attribute
        assert!(!needs_smem_attr_update(&cache, f1, 0));
        assert!(!needs_smem_attr_update(&cache, f1, 48 * 1024));
        // > 48 KiB triggers first time, then skips for equal or smaller sizes, re-triggers on larger
        assert!(needs_smem_attr_update(&cache, f1, 166_912));
        cache.insert(f1, 166_912);
        assert!(!needs_smem_attr_update(&cache, f1, 166_912));
        assert!(!needs_smem_attr_update(&cache, f1, 96 * 1024));
        assert!(needs_smem_attr_update(&cache, f1, 172_032));
        // Independent function handle tracks separately
        assert!(needs_smem_attr_update(&cache, f2, 96 * 1024));
    }

    #[test]
    fn validate_cluster_query_bounds() {
        assert_eq!(validate_cluster_query(1, 1, 192), Ok(1));
        assert_eq!(validate_cluster_query(2, 2, 192), Ok(4));
        assert_eq!(validate_cluster_query(2, 4, 192), Ok(8));
        assert_eq!(validate_cluster_query(4, 4, 256), Ok(16));
        assert!(validate_cluster_query(0, 2, 192).is_err());
        assert!(validate_cluster_query(2, 0, 192).is_err());
        assert!(validate_cluster_query(4, 8, 192).is_err());
        assert!(validate_cluster_query(2, 2, 0).is_err());
        assert!(validate_cluster_query(2, 2, 2048).is_err());
    }

    #[test]
    fn validate_cluster_launch_bounds_and_divisibility() {
        assert_eq!(validate_cluster_launch([1, 1, 1], [1, 1, 1]), Ok(1));
        assert_eq!(validate_cluster_launch([148, 1, 1], [2, 1, 1]), Ok(2));
        assert_eq!(validate_cluster_launch([8, 4, 2], [2, 2, 2]), Ok(8));
        assert_eq!(validate_cluster_launch([16, 4, 1], [4, 4, 1]), Ok(16));
        assert_eq!(validate_cluster_launch([4, 4, 4], [2, 2, 4]), Ok(16));

        // Zero cluster dimensions rejected
        assert!(validate_cluster_launch([2, 1, 1], [0, 1, 1]).is_err());
        assert!(validate_cluster_launch([2, 1, 1], [1, 0, 1]).is_err());
        assert!(validate_cluster_launch([2, 1, 1], [1, 1, 0]).is_err());

        // Volume > 16 or overflow rejected
        assert!(validate_cluster_launch([34, 1, 1], [17, 1, 1]).is_err());
        assert!(validate_cluster_launch([8, 4, 2], [4, 4, 2]).is_err());
        assert!(validate_cluster_launch([1, 1, 1], [u32::MAX, 2, 1]).is_err());

        // Grid non-divisibility rejected along each axis
        assert!(validate_cluster_launch([3, 1, 1], [2, 1, 1]).is_err());
        assert!(validate_cluster_launch([2, 3, 1], [2, 2, 1]).is_err());
        assert!(validate_cluster_launch([2, 2, 3], [1, 1, 2]).is_err());
    }
}
