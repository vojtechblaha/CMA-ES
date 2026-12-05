@echo off
setlocal
rem Usage: pipelines.bat [improvement|ranking] [kendall|weighted_kendall|ndcg] [control] [experiment] [custom_pfn|tabpfn_v3] [feature_extractor]
rem Set environment variables below before calling to override research-scale defaults.
set "TARGET=%~1"
if not defined TARGET set "TARGET=improvement"
set "METRIC=%~2"
if not defined METRIC set "METRIC=kendall"
set "CONTROL=%~3"
if not defined CONTROL set "CONTROL=top_fraction"
set "EXPERIMENT=%~4"
if not defined EXPERIMENT set "EXPERIMENT=demo_%TARGET%_%METRIC%"
set "MODEL_TYPE=%~5"
if not defined MODEL_TYPE set "MODEL_TYPE=custom_pfn"
set "FEATURE_EXTRACTOR=%~6"
if not defined FEATURE_EXTRACTOR set "FEATURE_EXTRACTOR=ela"
if not defined PYTHON set "PYTHON=python"
if not defined FUNCTION_START set "FUNCTION_START=1"
if not defined FUNCTION_END set "FUNCTION_END=24"
if not defined DIMENSION set "DIMENSION=5"
if not defined INSTANCES_END set "INSTANCES_END=15"
if not defined MAX_GENERATIONS set "MAX_GENERATIONS=1000"
if not defined MAX_TRUE_EVALS set "MAX_TRUE_EVALS=10000"
if not defined POP_SIZE set "POP_SIZE=10"
if not defined TRAIN_EPOCHS set "TRAIN_EPOCHS=25"
if not defined TRAIN_HIDDEN_DIM set "TRAIN_HIDDEN_DIM=128"
if not defined DEVICE set "DEVICE=cpu"
if not defined OUTPUT_DIR set "OUTPUT_DIR=results"
set "MODE_ARGS=--prediction_target %TARGET%"
if "%TARGET%"=="ranking" set "MODE_ARGS=%MODE_ARGS% --ranking_metric %METRIC% --evolution_control %CONTROL%"
set "MODE_ARGS=%MODE_ARGS% --model_type %MODEL_TYPE% --feature_extractor %FEATURE_EXTRACTOR%"
set "COMMON_ARGS=--output_dir "%OUTPUT_DIR%" --experiment_name %EXPERIMENT% --dimension %DIMENSION% --seed 42 --device %DEVICE%"
set "RUN_ARGS=--instances_start 1 --instances_end %INSTANCES_END% --max_generations %MAX_GENERATIONS% --max_true_evals %MAX_TRUE_EVALS% --pop_size %POP_SIZE%"
rem Generate every training function before any leave-one-function-out training.
for /L %%F in (%FUNCTION_START%,1,%FUNCTION_END%) do (
  "%PYTHON%" examples/run_coco_experiment.py %COMMON_ARGS% %MODE_ARGS% %RUN_ARGS% --function_id %%F --generate_dataset
  if errorlevel 1 exit /b 1
)
for /L %%F in (%FUNCTION_START%,1,%FUNCTION_END%) do (
  "%PYTHON%" examples/run_coco_experiment.py %COMMON_ARGS% %MODE_ARGS% --function_id %%F --train_decision_model --train_epochs %TRAIN_EPOCHS% --train_hidden_dim %TRAIN_HIDDEN_DIM%
  if errorlevel 1 exit /b 1
)
for /L %%F in (%FUNCTION_START%,1,%FUNCTION_END%) do (
  "%PYTHON%" examples/run_coco_experiment.py %COMMON_ARGS% %MODE_ARGS% %RUN_ARGS% --function_id %%F %EVAL_EXTRA_ARGS%
  if errorlevel 1 exit /b 1
)
endlocal
