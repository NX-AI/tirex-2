import torch

from tirex2 import TimeseriesType, load_model
from tirex2.plotting import plot_multivariate

"""
# load model
model = load_model("NX-AI/TiRex-2", device="mps")

# generate data - target expects time series of shape (n_targets, context_length)
context = torch.sin(torch.arange(128).float() / 8)
ts = TimeseriesType(target=context.unsqueeze(0), past_covariates=None, future_covariates=None)

forecast = model.forecast([ts], prediction_length=32, output_type="numpy")[0]

print(forecast)
"""

# import os

# for cuda home
# os.environ["CUDA_HOME"] = "/home/dan_yef/.local/cuda-nvcc-12.8"
# os.environ["CUDA_HOME"] = "/usr/local/cuda-13.0"
# os.environ["CUDA_HOME"] = "/usr/local/cuda-13.3"

# for nvcc
# os.environ["PATH"] = f"{os.environ['CUDA_HOME']}/bin:" + os.environ["PATH"]

# cuda libraries
# ld_library_path = os.environ.get("LD_LIBRARY_PATH", "")
# os.environ["LD_LIBRARY_PATH"] = (
#    f"{os.environ['CUDA_HOME']}/lib64"
#    + (":" + ld_library_path if ld_library_path else "")
# )


# load model
model = load_model("NX-AI/TiRex-2", device="cuda")


context = torch.sin(torch.arange(128).float() / 8)
ts = TimeseriesType(target=context.unsqueeze(0), past_covariates=None, future_covariates=None)

forecast = model.forecast([ts], prediction_length=32, output_type="gluonts")[0]
print(forecast)
