from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

from google.protobuf import descriptor as _descriptor, message as _message
from google.protobuf.internal import containers as _containers, enum_type_wrapper as _enum_type_wrapper

DESCRIPTOR: _descriptor.FileDescriptor

class OutputType(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    OUTPUT_TYPE_QUANTILES: _ClassVar[OutputType]
    OUTPUT_TYPE_MEAN: _ClassVar[OutputType]

OUTPUT_TYPE_QUANTILES: OutputType
OUTPUT_TYPE_MEAN: OutputType

class Tensor(_message.Message):
    __slots__ = ("shape", "values")
    SHAPE_FIELD_NUMBER: _ClassVar[int]
    VALUES_FIELD_NUMBER: _ClassVar[int]
    shape: _containers.RepeatedScalarFieldContainer[int]
    values: _containers.RepeatedScalarFieldContainer[float]
    def __init__(self, shape: _Optional[_Iterable[int]] = ..., values: _Optional[_Iterable[float]] = ...) -> None: ...

class Series(_message.Message):
    __slots__ = ("target", "past_covariates", "future_covariates")
    TARGET_FIELD_NUMBER: _ClassVar[int]
    PAST_COVARIATES_FIELD_NUMBER: _ClassVar[int]
    FUTURE_COVARIATES_FIELD_NUMBER: _ClassVar[int]
    target: Tensor
    past_covariates: Tensor
    future_covariates: Tensor
    def __init__(
        self,
        target: _Optional[_Union[Tensor, _Mapping]] = ...,
        past_covariates: _Optional[_Union[Tensor, _Mapping]] = ...,
        future_covariates: _Optional[_Union[Tensor, _Mapping]] = ...,
    ) -> None: ...

class StreamRequest(_message.Message):
    __slots__ = ("observations", "prediction_length", "output", "recut")
    OBSERVATIONS_FIELD_NUMBER: _ClassVar[int]
    PREDICTION_LENGTH_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_FIELD_NUMBER: _ClassVar[int]
    RECUT_FIELD_NUMBER: _ClassVar[int]
    observations: Series
    prediction_length: int
    output: OutputType
    recut: bool
    def __init__(
        self,
        observations: _Optional[_Union[Series, _Mapping]] = ...,
        prediction_length: _Optional[int] = ...,
        output: _Optional[_Union[OutputType, str]] = ...,
        recut: _Optional[bool] = ...,
    ) -> None: ...

class StreamResponse(_message.Message):
    __slots__ = ("stream_id", "forecast", "observations_seen")
    STREAM_ID_FIELD_NUMBER: _ClassVar[int]
    FORECAST_FIELD_NUMBER: _ClassVar[int]
    OBSERVATIONS_SEEN_FIELD_NUMBER: _ClassVar[int]
    stream_id: str
    forecast: Tensor
    observations_seen: int
    def __init__(
        self,
        stream_id: _Optional[str] = ...,
        forecast: _Optional[_Union[Tensor, _Mapping]] = ...,
        observations_seen: _Optional[int] = ...,
    ) -> None: ...

class ForecastRequest(_message.Message):
    __slots__ = ("stream_id", "context", "prediction_length", "output", "recut")
    STREAM_ID_FIELD_NUMBER: _ClassVar[int]
    CONTEXT_FIELD_NUMBER: _ClassVar[int]
    PREDICTION_LENGTH_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_FIELD_NUMBER: _ClassVar[int]
    RECUT_FIELD_NUMBER: _ClassVar[int]
    stream_id: str
    context: Series
    prediction_length: int
    output: OutputType
    recut: bool
    def __init__(
        self,
        stream_id: _Optional[str] = ...,
        context: _Optional[_Union[Series, _Mapping]] = ...,
        prediction_length: _Optional[int] = ...,
        output: _Optional[_Union[OutputType, str]] = ...,
        recut: _Optional[bool] = ...,
    ) -> None: ...

class ForecastResponse(_message.Message):
    __slots__ = ("stream_id", "forecast")
    STREAM_ID_FIELD_NUMBER: _ClassVar[int]
    FORECAST_FIELD_NUMBER: _ClassVar[int]
    stream_id: str
    forecast: Tensor
    def __init__(
        self, stream_id: _Optional[str] = ..., forecast: _Optional[_Union[Tensor, _Mapping]] = ...
    ) -> None: ...

class ScenariosRequest(_message.Message):
    __slots__ = ("stream_id", "future_covariates", "prediction_length", "output")
    STREAM_ID_FIELD_NUMBER: _ClassVar[int]
    FUTURE_COVARIATES_FIELD_NUMBER: _ClassVar[int]
    PREDICTION_LENGTH_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_FIELD_NUMBER: _ClassVar[int]
    stream_id: str
    future_covariates: _containers.RepeatedCompositeFieldContainer[Tensor]
    prediction_length: int
    output: OutputType
    def __init__(
        self,
        stream_id: _Optional[str] = ...,
        future_covariates: _Optional[_Iterable[_Union[Tensor, _Mapping]]] = ...,
        prediction_length: _Optional[int] = ...,
        output: _Optional[_Union[OutputType, str]] = ...,
    ) -> None: ...

class ScenariosResponse(_message.Message):
    __slots__ = ("stream_id", "observations_seen", "forecasts")
    STREAM_ID_FIELD_NUMBER: _ClassVar[int]
    OBSERVATIONS_SEEN_FIELD_NUMBER: _ClassVar[int]
    FORECASTS_FIELD_NUMBER: _ClassVar[int]
    stream_id: str
    observations_seen: int
    forecasts: _containers.RepeatedCompositeFieldContainer[Tensor]
    def __init__(
        self,
        stream_id: _Optional[str] = ...,
        observations_seen: _Optional[int] = ...,
        forecasts: _Optional[_Iterable[_Union[Tensor, _Mapping]]] = ...,
    ) -> None: ...

class CloseRequest(_message.Message):
    __slots__ = ("stream_id",)
    STREAM_ID_FIELD_NUMBER: _ClassVar[int]
    stream_id: str
    def __init__(self, stream_id: _Optional[str] = ...) -> None: ...

class CloseResponse(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...
