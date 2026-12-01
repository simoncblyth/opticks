what_job_metadata_should_benchmarking_capture
==============================================

What benchmarking should capture:

0. ENVSET path on cvmfs - which captures the version of the code in use
1. command line
2. "SProf.txt" job profiling file, see notes on that in the below

   * https://github.com/simoncblyth/opticks/blob/master/notes/sop/profiling_opticks_running_with_SProf.rst
   * SProf.txt is written into the invoking directory when the below envvar is set::

          export SProf__WRITE=1   

   * the small SProf.txt file gives detailed information of what happened when
     using microseconds since the epoch timestamps 

3. "run_meta.txt" metadata file written into invoking directory (by SEvt::SaveRunMeta)
   with config values





