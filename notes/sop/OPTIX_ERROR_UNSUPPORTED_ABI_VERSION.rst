OPTIX_ERROR_UNSUPPORTED_ABI_VERSION
=====================================


I was surprised to find the below error on L20 when it has the same compute capability
as RTX 5000 Ada - which I do my development on::

   self.toptask.run()
   RuntimeError: OPTIX_ERROR_UNSUPPORTED_ABI_VERSION: OPTIX_CHECK  call : 'optixInit()' failed: (/home/blyth/opticks/CSGOptiX/Ctx.cc:61)
   OPTIX_ERROR_UNSUPPORTED_ABI_VERSION

Could that be caused by an older NVIDIA driver that is not compatible with cuda
13.1 optix 9.1  - forcing testing to use an old build against cuda 12.4 optix
8.0 ?



Gemini
-------

OPTIX_ERROR_UNSUPPORTED_ABI_VERSION (7801) inside optixInit() (which calls
optixQueryFunctionTable() using the OPTIX_ABI_VERSION compiled into your
headers) happens when the installed NVIDIA display driver's OptiX runtime
(libnvoptix.so) is too old for the OptiX SDK version your binary/module was
compiled against, rather than a compute-capability difference between the L20
(sm_89) and RTX 5000 Ada (sm_89).
  

Why This Happens on the L20 Node
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* OptiX 9.1 requires R590+: OptiX SDK 9.1.0 requires an NVIDIA R590 (590.xx) or
  newer driver. If the L20 node is still running an older driver (for example, an
  R550/R570/R580 branch or an earlier CUDA 12.4 era driver), optixInit() will
  reject the OptiX 9.1 ABI table.

* Why sm_89 isn't the culprit: Both L20 and RTX 5000 Ada share sm_89 and 3rd-gen
  RT cores. A mismatch in sm_XX or PTX/IR target would show up during
  module/pipeline compilation or launch—not during optixInit() ABI negotiation.

* Why testing falls back to CUDA 12.4 / OptiX 8.0: OptiX 8.0.0 requires an R535+
  driver.  If the L20 host driver is below R590 (say 535.xx–580.xx), an OptiX 9.1
  build fails at optixInit(), while a build targeting OptiX 8.0 / CUDA 12.4 can
  still negotiate a supported ABI on that driver—though you lose OptiX 9.x
  features and any sm_120 / CUDA 13.1 tooling you rely on elsewhere.   


How to Check the L20 driver and loaded libnvoptix.so
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 
nvidia-smi reports driver 590.xx or newer, and ldconfig -p | grep nvoptix
points to the active driver library path





