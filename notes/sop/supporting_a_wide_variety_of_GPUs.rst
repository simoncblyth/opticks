supporting_a_wide_variety_of_GPUs
====================================

How can I get a single Opticks executable to work on a wide range of GPUs including::

    RTX 6000 Blackwell
    RTX 5000 Ada
    L4
    A100
    V100

I currently use the config::

   # config system level pre-requisites
    #export OPTICKS_CUDA_PREFIX=/usr/local/cuda-11.7
    #export OPTICKS_CUDA_PREFIX=/usr/local/cuda-12.4    ## USED UNTIL JUN 2026
    export OPTICKS_CUDA_PREFIX=/usr/local/cuda-13.1     ## TEST FROM JUN 2026

    #export OPTICKS_OPTIX_PREFIX=/cvmfs/opticks.ihep.ac.cn/external/OptiX_750
    #export OPTICKS_OPTIX_PREFIX=/cvmfs/opticks.ihep.ac.cn/external/OptiX_760
    #export OPTICKS_OPTIX_PREFIX=/cvmfs/opticks.ihep.ac.cn/external/OptiX_770
    #export OPTICKS_OPTIX_PREFIX=/cvmfs/opticks.ihep.ac.cn/external/OptiX_800    ## USED UNTIL JUN 2026
    export OPTICKS_OPTIX_PREFIX=/cvmfs/opticks.ihep.ac.cn/external/OptiX_910     ## TEST FROM JUN 2026

    ## should set to lowest CC that wish to support, not the highest
    ##export OPTICKS_COMPUTE_CAPABILITY=70   ## CUDA 13.1 DROPS SUPPORT FOR VOLTA
    export OPTICKS_COMPUTE_CAPABILITY=89

    ## comma delimited list of the CC of GPUs that wish to build for
    #export OPTICKS_COMPUTE_ARCHITECTURES=70,89
    export OPTICKS_COMPUTE_ARCHITECTURES=89,120   ## 120 FOR RTX PRO 6000 BLACKWELL



To run a single Opticks binary across V100 (sm_70), A100 (sm_80), L4 / RTX 5000
Ada (sm_89), and RTX 6000 Blackwell (sm_120), you cannot use a single CUDA 13.x
build if V100 (sm_70) must be supported. NVIDIA dropped Volta (sm_70) support
starting in CUDA 13

* V100 (sm_70) is excluded by CUDA 13.1: CUDA 13 removed Volta (sm_70)
  compilation/runtime support, so a CUDA 13.1 build cannot target V100

* A100 (sm_80) is missing from OPTICKS_COMPUTE_ARCHITECTURES=89,120: Even if
  PTX JIT fallback is available on some paths, explicitly including 80 avoids
  runtime JIT delays or failures on A100.

* OptiX driver & ABI compatibility: Ensure the host NVIDIA driver on every target
  node meets the minimum driver version required by both your CUDA toolkit and
  your OptiX SDK version (OptiX_910 vs OptiX_800), and verify that CMake passes
  all listed architectures as sm_<cc> cubins plus a forward-compatible
  compute_<max> PTX fallback where supported.



Recommended Build Matrix for All 5 GPUs
-----------------------------------------


Build A — Modern GPUs (A100 80, L4 & RTX 5000 Ada 89, RTX 6000 Blackwell 120):
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

::

    export OPTICKS_CUDA_PREFIX=/usr/local/cuda-13.1
    export OPTICKS_OPTIX_PREFIX=/cvmfs/opticks.ihep.ac.cn/external/OptiX_910
    export OPTICKS_COMPUTE_CAPABILITY=80
    export OPTICKS_COMPUTE_ARCHITECTURES=80,89,120


Build B — Legacy Volta Support (V100 70, plus A100 80 / Ada 89 if supported by your CUDA 12.x + OptiX build):
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

::

    export OPTICKS_CUDA_PREFIX=/usr/local/cuda-12.4
    export OPTICKS_OPTIX_PREFIX=/cvmfs/opticks.ihep.ac.cn/external/OptiX_800
    export OPTICKS_COMPUTE_CAPABILITY=70
    export OPTICKS_COMPUTE_ARCHITECTURES=70,80,89





I use .optixir and SER can that work across both optix versions ?
-------------------------------------------------------------------

Yes—with caveats. Shader Execution Reordering (SER) was introduced in OptiX
8.0.0 and remains available in OptiX 9.1.0, and .optixir modules are supported
in both SDKs.  However, a single binary or .optixir artifact built against one
OptiX SDK major/minor line cannot always be mixed freely across OptiX 8.0 and
OptiX 9.1 without accounting for API changes, driver requirements, and
per-architecture behavior.

1. Compatibility Across OptiX 8.0 and OptiX 9.1

* SER (optixTraverse / optixReorder / optixInvoke): Both OptiX 8.0+ and OptiX 9.x
  support SER, and on GPUs without hardware SER support (such as Volta sm_70 or
  Ampere sm_80), OptiX handles SER gracefully via software/no-op behavior while
  Ada (sm_89) and Blackwell (sm_120) can leverage hardware/driver reordering
  paths. Note that OptiX 9.0/9.1 introduced API changes and deprecations (such as
  stricter rules around calling optixTrace inside direct callables/OptiX-enabled
  functions), so your device code must compile cleanly under the target OptiX
  headers.

* .optixir Modules: OptiX IR (.optixir) is compiled from CUDA device code via
  nvcc -optix-ir and consumed by the OptiX runtime/driver when creating modules.
  Because OptiX device intrinsics and ABI details evolve between major releases
  (8.x vs 9.x), you should treat .optixir files as paired with the OptiX
  SDK/toolchain build that produced them rather than assuming drop-in
  cross-version reuse between OptiX 8.0 and OptiX 9.1.

* Host Driver Floor: OptiX 9.0/9.1 requires newer NVIDIA host drivers (R570+ for
  OptiX 9.0, and matching recent production drivers for OptiX 9.1 / CUDA 13.1),
  whereas older nodes running legacy drivers may only satisfy OptiX 8.0.

2. Practical Way to Support Both SDKs and All GPUs

* Build separate artifacts per OptiX + CUDA stack (e.g., OptiX 8.0 / CUDA 12.x
  for V100 + older driver nodes, and OptiX 9.1 / CUDA 13.1 for A100 / Ada /
  Blackwell nodes): Keep .optixir outputs isolated per build prefix so an OptiX 8
  binary never loads an OptiX 9 .optixir module (or vice versa).

* Guard or query SER behavior if needed: Keep SER calls behind clean
  device/host paths so you can toggle or profile SER across Ada (sm_89) and
  Blackwell (sm_120) vs. A100 (sm_80) / V100 (sm_70) without code duplication.

* Verify driver versions on every target node: Check nvidia-smi before
  deploying an OptiX 9.1 + CUDA 13.1 binary so nodes with older drivers route to
  the OptiX 8.0 build.



Confirm Target Node Driver Versions
-------------------------------------

Run nvidia-smi on each target GPU host to verify the installed driver version
meets the minimum required by OptiX 9.1 / CUDA 13.1 versus OptiX 8.0.
Verification: Every node intended for the OptiX 9.1 build reports a supported
driver version with no initialization errors.



STEPS
------

1. create cuda12.4(?) Docker image
2. relocate https://code.ihep.ac.cn/blyth/opticks/ into JUNO/offline/
3. setup ~/opticks/.gitlab-ci.yml to do pure Opticks tag builds that a published to cvmfs (just like OJ builds)

   * define build matrix of configurations - can we drop old Geant4 to avoid combinatoric explosion

4. extend JUNOSW .gitlab-ci for needed configs


IDEA : Automate Opticks builds with Gitlab-CI ?
-----------------------------------------------

Current Opticks builds are done locally on Ada 5000 Workstation following the steps
defined in::

    ~/opticks/addtag.sh

Given that there are now multiple configs from Geant4 version and now CUDA version
it seems appropriate to formalize the build into gitlab-ci sharing the same Docker
images like::

    image: simoncblyth/junosw:el9.4-cuda13.1-opticks

HMM: Tao informs that there are no standard runners - will
need to move Opticks within https://code.ihep.ac.cn/JUNO/offline/
to use the offline runners.


