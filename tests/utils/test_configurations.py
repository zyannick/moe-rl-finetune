from pathlib import Path

import pytest

from src.utils.configurations import (
    LoggingParams,
    ModelParams,
    MoERLConfig,
    SystemParams,
    TrainingParams,
)


def test_system_params_defaults():
    params = SystemParams()
    assert isinstance(params.python_version, str)
    assert isinstance(params.pytorch_version, str)
    assert isinstance(params.cuda_version, str)
    assert isinstance(params.platform, str)
    assert isinstance(params.cpu_info, str)
    assert isinstance(params.gpu_info, str)


def test_model_params_validation():
    with pytest.raises(ValueError):
        ModelParams(pretrained_model_name="", dataset_name="GSM8K")
    with pytest.raises(ValueError):
        ModelParams(pretrained_model_name="some/model", dataset_name="")
    params = ModelParams()
    assert params.pretrained_model_name
    assert params.dataset_name


def test_logging_params_defaults():
    params = LoggingParams()
    assert params.use_mlflow is True
    assert params.log_dir == "./logs"
    assert params.log_level == "info"
    assert params.experiment_name == "ppo_moe_experiment"
    assert params.mlflow_tracking_uri == "http://localhost:5000"
    assert params.log_interval == 100
    assert params.save_interval == 1000


def test_training_params_validation():
    with pytest.raises(ValueError):
        TrainingParams(learning_rate=0)
    with pytest.raises(ValueError):
        TrainingParams(batch_size=0)
    with pytest.raises(ValueError):
        TrainingParams(mini_batch_size=0)
    with pytest.raises(ValueError):
        TrainingParams(num_epochs=0)
    params = TrainingParams()
    assert 1e-9 < params.learning_rate < 1.0
    assert 0 < params.batch_size <= 1024
    assert 0 < params.mini_batch_size <= 1024
    assert params.num_epochs > 0


def test_moerlconfig_defaults_and_properties(tmp_path):
    config = MoERLConfig()
    config.model_post_init(None)
    assert isinstance(config.checkpoint_path, Path)
    assert config.experiment_name == config.logging_params.experiment_name
    assert config.project_name == config.base_params.project_name
    assert config.seed == config.base_params.seed
    assert config.pretrained_model_name == config.model_params.pretrained_model_name
    assert config.dataset_name == config.model_params.dataset_name
    assert config.log_dir == config.logging_params.log_dir
    assert config.mlflow_tracking_uri == config.logging_params.mlflow_tracking_uri
    assert config.output_dir == config.base_params.output_dir
    datapath = config.datapath
    assert isinstance(datapath, Path)
    assert datapath.exists()


def test_moerlconfig_set_checkpoint_path():
    config = MoERLConfig()
    path = config.set_checkpoint_path()
    assert isinstance(path, Path)
    assert config.pretrained_model_name.replace("/", "_") in str(path)
    assert config.dataset_name.lower() in str(path)


def test_moerlconfig_from_argparse():
    cli_dict = {
        "pipeline_stage": "test_stage",
        "checkpoint_path": None,
        "output_dir": "./custom_outputs",
        "data_dir": "./custom_data",
        "project_name": "custom_project",
        "seed": 123,
        "pretrained_model_name": "custom/model",
        "dataset_name": "custom_dataset",
        "use_mlflow": False,
        "log_dir": "./custom_logs",
        "experiment_name": "custom_experiment",
        "learning_rate": 1e-4,
        "batch_size": 16,
        "num_epochs": 3,
    }
    config = MoERLConfig.from_argparse(cli_dict)
    assert config.pipeline_stage == "test_stage"
    assert config.base_params.output_dir == "./custom_outputs"
    assert config.base_params.data_dir == "./custom_data"
    assert config.base_params.project_name == "custom_project"
    assert config.base_params.seed == 123
    assert config.model_params.pretrained_model_name == "custom/model"
    assert config.model_params.dataset_name == "custom_dataset"
    assert config.logging_params.use_mlflow is False
    assert config.logging_params.log_dir == "./custom_logs"
    assert config.logging_params.experiment_name == "custom_experiment"
    assert config.training_params.learning_rate == 1e-4
    assert config.training_params.batch_size == 16
    assert config.training_params.num_epochs == 3


def test_moerlconfig_create_directories(tmp_path):
    config = MoERLConfig()
    config.checkpoint_path = tmp_path / "checkpoints"
    config.base_params.output_dir = str(tmp_path / "outputs")
    config.logging_params.log_dir = str(tmp_path / "logs")
    config.base_params.data_dir = str(tmp_path / "data")
    config.model_params.dataset_name = "testdataset"
    config.create_directories()
    assert config.checkpoint_path.exists()
    assert Path(config.base_params.output_dir).exists()
    assert Path(config.logging_params.log_dir).exists()
    assert config.datapath.exists()
