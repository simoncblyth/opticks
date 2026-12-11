cmake_minimum_required(VERSION 3.27 FATAL_ERROR)
set(name CSGOptiX)
project(${name} VERSION 0.1.0 LANGUAGES CXX CUDA)
include(OpticksBuildOptions)

set(Custom4_VERBOSE ON)
find_package(Custom4 CONFIG)

find_package(CUDAToolkit REQUIRED)

# 1. Attempt to find the modern CUDA 13+ CCCL layout
find_package(CCCL QUIET PATHS "${CUDAToolkit_LIBRARY_DIR}/cmake/cccl")


find_package(SysRap REQUIRED)
find_package(QUDARap REQUIRED)
find_package(CSG REQUIRED)

set(OpticksOptiX_VERBOSE ON)
find_package(OpticksOptiX REQUIRED MODULE)

get_target_property(CSG_INCLUDE_DIRS Opticks::CSG INTERFACE_INCLUDE_DIRECTORIES)


message(STATUS "${name} Custom4_FOUND:${Custom4_FOUND}  " )
message(STATUS "${name} CSG_FOUND     : ${CSG_FOUND} ")
message(STATUS "${name} CSG_INCLUDE_DIRS : ${CSG_INCLUDE_DIRS} ")
message(STATUS "${name} OpticksOptiX_VERSION  : ${OpticksOptiX_VERSION} ")

set(buildenvpath ${CMAKE_CURRENT_BINARY_DIR}/buildenv.sh)
file(WRITE ${buildenvpath} "export OPTIX_VERSION=${OpticksOptiX_VERSION}\n")
message(STATUS "write to buildenvpath ${buildenvpath} ")



set(SOURCES)
set(OPTIX_SOURCES)


list(APPEND SOURCES
    Params.cc
    CSGOptiX.cc
    Frame.cc
    CSGOPTIX_LOG.cc

    Ctx.cc
    Properties.cc
    GAS.cc
    GAS_Builder.cc
    PIP.cc
    IAS.cc
    IAS_Builder.cc
    SBT.cc
)

list(APPEND PRIVATE_HEADERS
    Params.h
)
list(APPEND HEADERS
    CSGOptiX.h

    CSGOptiX_RG.h
    CSGOptiX_MS.h
    CSGOptiX_CH.h
    CSGOptiX_IS.h
    CSGOptiX_IS_alt.h

    CSGOptiXService.h
    CSGOPTIX_API_EXPORT.hh
    CSGOPTIX_LOG.hh
)

list(APPEND OPTIX_SOURCES
    CSGOptiX7.cu
    CSGOptiX7_alt.cu
    Check.cu
)






message(STATUS "OPTIX_SOURCES : ${OPTIX_SOURCES} ")


add_library( ${name}_OPTIX OBJECT ${OPTIX_SOURCES} )


set_target_properties( ${name}_OPTIX
    PROPERTIES
       # CUDA_PTX_COMPILATION ON
         CUDA_OPTIX_COMPILATION ON        ## Formerly "CUDA_PTX_COMPILATION ON" - CAUTION CUDA_OPTIX_COMPILATION REQUIRES cmake 3.27
         POSITION_INDEPENDENT_CODE ON
         CUDA_SEPARABLE_COMPILATION ON
)

add_library( ${name} SHARED ${SOURCES} ${HEADERS}     )
add_dependencies( ${name} ${name}_OPTIX )



## CAUTION : DUPLICATION BETWEEN HERE AND sysrap/CMakeLists.txt
set(CSGOptiX_COMPILE_DEFINITIONS_PUBLIC

    $<$<CONFIG:Debug>:CONFIG_Debug>
    $<$<CONFIG:RelWithDebInfo>:CONFIG_RelWithDebInfo>
    $<$<CONFIG:Release>:CONFIG_Release>
    $<$<CONFIG:MinSizeRel>:CONFIG_MinSizeRel>
    $<$<CONFIG:Debug>:DEBUG_PIDX>
    $<$<CONFIG:Debug>:DEBUG_PIDXYZ>
    $<$<CONFIG:Release>:PRODUCTION>

    RNG_PHILOX

    WITH_SIMULATE
    WITH_SIMTRACE
    WITH_RENDER
    OPTICKS_CSGOPTIX
)

# NB these definitions apply to both ${name} AND ${name}_OPTIX
set(CSGOptiX_COMPILE_DEFINITIONS_PRIVATE
    WITH_THRUST
    WITH_SER
    WITH_SER_BEST
)

set(CSGOptiX_COMPILE_DEFINITIONS_PRIVATE__DEFS_NOT_CURRENTLY_USED

    WITH_KERNEL_PROFILE
)





# compilation to .optixir required removal of int128
# binary search reveals culprit as <thrust/complex.h> included from 4MultiLayrStack.h
# see ~/opticks/notes/optixir.rst

set(CSGOptiX_COMPILE_DEFINITIONS_PRIVATE_OPTIX
    _LIBCUDACXX_HAS_NO_INT128=1
    CCCL_DISABLE_INT128_SUPPORT=1
)


if(Custom4_FOUND)
   list(APPEND CSGOptiX_COMPILE_DEFINITIONS_PUBLIC WITH_CUSTOM4)
endif()


target_compile_definitions( ${name}         PUBLIC  "${CSGOptiX_COMPILE_DEFINITIONS_PUBLIC}" )
target_compile_definitions( ${name}_OPTIX   PUBLIC  "${CSGOptiX_COMPILE_DEFINITIONS_PUBLIC}" )

target_compile_definitions( ${name}         PRIVATE "${CSGOptiX_COMPILE_DEFINITIONS_PRIVATE}" )
target_compile_definitions( ${name}_OPTIX   PRIVATE "${CSGOptiX_COMPILE_DEFINITIONS_PRIVATE}" )
target_compile_definitions( ${name}_OPTIX   PRIVATE "${CSGOptiX_COMPILE_DEFINITIONS_PRIVATE_OPTIX}" )

set_target_properties(${name}_OPTIX PROPERTIES CUDA_ARCHITECTURES "${COMPUTE_CAPABILITY}")  ## single integer CC of oldest GPU

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)  ## write compile_commands.json into build dir



target_compile_options( ${name}_OPTIX
   PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -Xcompiler -fPIC -lineinfo>
)


#[=[


Have been using                :  -O2 --use_fast_math -Xcompiler -fPIC
To help with launch fail debug :      --use_fast_math -Xcompiler -fPIC -lineinfo


CUDA_ARCHITECTURES
--------------------

Note that for ptx generation must specify a single GPU architecture otherwise::

    nvcc fatal   : Option '--ptx (-ptx)' is not allowed when compiling for multiple GPU architectures

Compile Definition Notes
----------------------------



WITH_THRUST
~~~~~~~~~~~~

* WITH_THRUST is needed for Custom4 on GPU complex math functions used by qpmt.h

* However Custom4 also used on CPU without WITH_THRUST (eg by junosw), so
  the WITH_THRUST definition must be PRIVATE to avoid interference with other
  Custom4 usage

#]=]



#[=[
      ${CSG_INCLUDE_DIRS}
/usr/local/cuda-12.4/include;/data1/blyth/local/opticks_Debug/include/CSG;/data1/blyth/local/opticks_Debug/externals/glm/glm;/data1/blyth/local/opticks_Debug/include/CSG

      $<BUILD_INTERFACE:/dummy/cx/begin/build>
      $<INSTALL_INTERFACE:/dummy/cx/begin/install>

      $<BUILD_INTERFACE:/dummy/cx/end/build>
      $<INSTALL_INTERFACE:/dummy/cx/end/install>
      ${CUDA_INCLUDE_DIRS}
#]=]


target_include_directories(${name}
   PUBLIC
      $<BUILD_INTERFACE:${OPTICKS_PREFIX}/externals/glm/glm>
      $<INSTALL_INTERFACE:externals/glm/glm>
      ${OpticksOptiX_INCLUDE}
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
)

target_include_directories(${name}_OPTIX
   PUBLIC
      ${OpticksOptiX_INCLUDE}
      $<BUILD_INTERFACE:${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}>
      $<BUILD_INTERFACE:${OPTICKS_PREFIX}/include/SysRap>
      $<BUILD_INTERFACE:${OPTICKS_PREFIX}/include/CSG>
      $<BUILD_INTERFACE:${OPTICKS_PREFIX}/include/QUDARap>
)

if(Custom4_FOUND)
   target_include_directories( ${name}_OPTIX PUBLIC ${Custom4_INCLUDE_DIR})
endif()


target_link_libraries(${name}
     PUBLIC
         CUDA::cudart
         Opticks::OptiX
         Opticks::CSG
         Opticks::QUDARap
)


# for CUDA 13.1 thrust header layout
if(TARGET CCCL::CCCL)
    target_link_libraries(${name} PRIVATE CCCL::CCCL)   # CUDA 13.x+ path
else()
    # CUDA 11/12 legacy fallback
    if(TARGET CUDA::toolkit)
        target_link_libraries(${name} PRIVATE CUDA::toolkit)
    elseif(CUDAToolkit_INCLUDE_DIRS)
        target_include_directories(${name} PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    endif()
endif()


# avoid CUDA 13.1 warnings from compilation of cuda stub internals
#target_compile_options(${name} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wno-deprecated-declarations>)




#[=[
THE BELOW BLOCK IS JUST FOR CREATING A FLATTENED KERNEL
#]=]


set(KERNEL_TARGET_NAME "${name}_OPTIX")
get_target_property(KERNEL_TARGET_INCLUDES ${KERNEL_TARGET_NAME} INCLUDE_DIRECTORIES)

set(KERNEL_NVCC_INC_ARGS "")

foreach(PROP_NAME INCLUDE_DIRECTORIES INTERFACE_INCLUDE_DIRECTORIES)
    get_target_property(KERNEL_TARGET_INCS ${KERNEL_TARGET_NAME} ${PROP_NAME})
    if(KERNEL_TARGET_INCS)
        foreach(INC ${KERNEL_TARGET_INCS})
            string(REGEX REPLACE "^\\$<BUILD_INTERFACE:(.*)>$" "\\1" CLEAN_INC "${INC}")
            if(IS_ABSOLUTE "${CLEAN_INC}")
                list(APPEND KERNEL_NVCC_INC_ARGS "-I${CLEAN_INC}")
            endif()
        endforeach()
    endif()
endforeach()

list(REMOVE_DUPLICATES KERNEL_NVCC_INC_ARGS)
#message(STATUS "KERNEL_NVCC_INC_ARGS ${KERNEL_NVCC_INC_ARGS} ")


# 2. Gather and evaluate compile definitions (handling generator expressions)
get_target_property(RAW_DEFS ${KERNEL_TARGET_NAME} COMPILE_DEFINITIONS)
set(KERNEL_NVCC_DEF_ARGS "")

if(RAW_DEFS)
    string(TOUPPER "${CMAKE_BUILD_TYPE}" ACTIVE_CONFIG)
    if(NOT ACTIVE_CONFIG)
        set(ACTIVE_CONFIG "RELEASE") # Default fallback if CMAKE_BUILD_TYPE is empty
    endif()

    foreach(DEF ${RAW_DEFS})
        # Check if the definition is wrapped in a config-specific generator expression
        if(DEF MATCHES "\\\$<\\\$<CONFIG:([A-Za-z0-9_-]+)>:([A-Za-z0-9_=-]+)>")
            string(TOUPPER "${CMAKE_MATCH_1}" CONFIG_MATCH)
            set(DEF_MATCH "${CMAKE_MATCH_2}")
            # Only include it if it matches our active build configuration
            if(CONFIG_MATCH STREQUAL ACTIVE_CONFIG)
                list(APPEND KERNEL_NVCC_DEF_ARGS "-D${DEF_MATCH}")
            endif()
        elseif(DEF MATCHES "\\\$<")
            # Skip complex/unhandled generator expressions gracefully
            continue()
        else()
            # Standard unconditional definition (e.g., RNG_PHILOX, WITH_SIMULATE)
            list(APPEND KERNEL_NVCC_DEF_ARGS "-D${DEF}")
        endif()
    endforeach()
    list(REMOVE_DUPLICATES KERNEL_NVCC_DEF_ARGS)
    #message(STATUS "KERNEL_NVCC_DEF_ARGS ${KERNEL_NVCC_DEF_ARGS} ")

endif()



set(KERNEL_SOURCE_FILE    "${CMAKE_CURRENT_SOURCE_DIR}/CSGOptiX7.cu")
set(FLATTENED_OUTPUT_FILE "${CMAKE_CURRENT_BINARY_DIR}/CSGOptiX7_flattened.ii")
set(PARSED_FLATTENED_OUTPUT_FILE "${CMAKE_CURRENT_BINARY_DIR}/CSGOptiX7_flattened_ii_parsed.txt")
set(STRING_PARSED_FLATTENED_OUTPUT_FILE "${CMAKE_CURRENT_BINARY_DIR}/CSGOptiX7_flattened_ii_string_parsed.txt")
set(INCLUDE_TREE_FILE      "${CMAKE_CURRENT_BINARY_DIR}/CSGOptiX7_include_tree.txt")
set(PARSER_SCRIPT         "${CMAKE_CURRENT_SOURCE_DIR}/../bin/parse_ii.py")

# Convert CMake lists into space-separated strings for safe shell execution
string(REPLACE ";" " " SAFE_INC_ARGS "${KERNEL_NVCC_INC_ARGS}")
string(REPLACE ";" " " SAFE_DEF_ARGS "${KERNEL_NVCC_DEF_ARGS}")


add_custom_target(flatten_csgoptix_kernel ALL
    # Step A: Run nvcc preprocessor and redirect -Xcompiler -H (stderr) to a file
    COMMAND ${CMAKE_COMMAND} -E echo "Running nvcc preprocessor and generating include tree..."
    COMMAND sh -c "${CMAKE_CUDA_COMPILER} -E '${KERNEL_SOURCE_FILE}' -o '${FLATTENED_OUTPUT_FILE}' ${SAFE_INC_ARGS} ${SAFE_DEF_ARGS} -std=c++17 -arch=compute_75 -Xcompiler -H 2> '${INCLUDE_TREE_FILE}'"

    # -E            : dump flattened source with all includes included recursively
    # -Xcompiler -H : dump include tree

    # Step B: Report path and line count cleanly
    COMMAND ${CMAKE_COMMAND} -E echo "--------------------------------------------------"
    COMMAND ${CMAKE_COMMAND} -E echo "[Monitoring] Flattened Kernel Path               : ${FLATTENED_OUTPUT_FILE} "
    COMMAND            sh -c "printf '[Monitoring] Flattened Kernel Total Line Count   : ' && wc -l < '${FLATTENED_OUTPUT_FILE}'"
    COMMAND ${CMAKE_COMMAND} -E echo "[Monitoring] Parsed Flattened Kernel Path        : ${PARSED_FLATTENED_OUTPUT_FILE} "
    COMMAND ${CMAKE_COMMAND} -E echo "[Monitoring] String Parsed Flattened Kernel Path : ${STRING_PARSED_FLATTENED_OUTPUT_FILE} "
    COMMAND ${CMAKE_COMMAND} -E echo "[Monitoring] Include Tree Log Path               : ${INCLUDE_TREE_FILE}"
    COMMAND ${CMAKE_COMMAND} -E echo " SAFE_INC_ARGS                                   : ${SAFE_INC_ARGS} "
    COMMAND ${CMAKE_COMMAND} -E echo " SAFE_DEF_ARGS                                   : ${SAFE_DEF_ARGS} "
    COMMAND sh -c "python3 ${PARSER_SCRIPT} '${FLATTENED_OUTPUT_FILE}' > '${PARSED_FLATTENED_OUTPUT_FILE}'"
    COMMAND sh -c "python3 ${PARSER_SCRIPT} '${FLATTENED_OUTPUT_FILE}' 'string' > '${STRING_PARSED_FLATTENED_OUTPUT_FILE}'"
    COMMAND ${CMAKE_COMMAND} -E echo "--------------------------------------------------"

    DEPENDS "${KERNEL_SOURCE_FILE}"
    COMMENT "Generating flattened header monitoring file for CSGOptiX7.cu..."
    VERBATIM
)


#[=[
THE ABOVE BLOCK IS JUST FOR CREATING A FLATTENED KERNEL
#]=]








#set(BUILD_WITH_NANOBIND OFF)
set(BUILD_WITH_NANOBIND ON)
if(BUILD_WITH_NANOBIND)

    find_package(Python 3.8 COMPONENTS Interpreter Development REQUIRED)
    execute_process(
      COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
      OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)

    find_package(nanobind CONFIG)
    message(STATUS "${name} nanobind_ROOT  : ${nanobind_ROOT} ")
    message(STATUS "${name} nanobind_FOUND : ${nanobind_FOUND} ")

    set(py_ext opticks_${name})

    if(nanobind_FOUND)
       nanobind_add_module(${py_ext} NB_STATIC ${py_ext}.cc)
       target_link_libraries(${py_ext} PUBLIC ${name})

       # 1. Force order: lib -> python module -> stub
       add_dependencies(${py_ext} ${name})

       # 2. Add the stub generation
       nanobind_add_stub(
            ${py_ext}_stub
            MODULE ${py_ext}
            OUTPUT ${py_ext}.pyi
            PYTHON_PATH ${CMAKE_CURRENT_BINARY_DIR}
       )


       # 3. Explicitly link the stub target to the module to help order
       add_dependencies(${py_ext}_stub ${py_ext})

       # 4. CRITICAL: Tell the dynamic linker where to find libCSGOptiX.so during stubgen
       # This environment variable is used by the execute_process inside nanobind_add_stub
       set_property(TARGET ${py_ext}_stub PROPERTY
            ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}:$ENV{LD_LIBRARY_PATH}"
       )


       install(TARGETS ${py_ext} LIBRARY DESTINATION py)
       install(FILES ${CMAKE_CURRENT_BINARY_DIR}/${py_ext}.pyi DESTINATION py)
    endif()

endif()

#[=[
Use from python with: "import opticks_CSGOptiX as cx"
#]=]

set(INSTALLED_SCRIPTS
   cxr_min.sh
   cxr_min_debug.sh
   cxr_min_anim.sh

   cxt_min.sh
   cxt_min.py

   cxs_min.sh
   cxs_min_scan.sh
   cxs_min_ser.sh

   cxs_min.py
   cxs_min_AB.py
   cxs_min_lite.py
   cxs_min_hlm.py
)

install( TARGETS ${name}_OPTIX OBJECTS DESTINATION optix )
install(FILES ${HEADERS}  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(PROGRAMS ${INSTALLED_SCRIPTS} DESTINATION bin)

add_subdirectory(tests)

bcm_deploy(TARGETS ${name} NAMESPACE Opticks:: SKIP_HEADER_INSTALL)


