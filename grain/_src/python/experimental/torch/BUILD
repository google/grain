
package(default_visibility = ["//grain:__subpackages__"])

licenses(["notice"])

py_library(
    name = "pytree",
    srcs = ["pytree.py"],
    srcs_version = "PY3",
    deps = [
        "//grain/_src/core:tree_lib",
        "@abseil-py//absl/logging",
        "@pypi//cloudpickle:pkg",
    ],
)

py_library(
    name = "batch",
    srcs = ["batch.py"],
    srcs_version = "PY3",
    deps = [
        ":pytree",
        "//grain/_src/python/dataset",
        "//grain/_src/python/dataset:base",
    ],
)

py_library(
    name = "random_map",
    srcs = ["random_map.py"],
    srcs_version = "PY3",
    deps = [
        "//grain/_src/core:transforms",
    ],
)

py_library(
    name = "distributed",
    srcs = ["distributed.py"],
    srcs_version = "PY3",
)

py_library(
    name = "checkpoint",
    srcs = ["checkpoint.py"],
    srcs_version = "PY3",
    deps = [":distributed"],
)

py_library(
    name = "options",
    srcs = ["options.py"],
    srcs_version = "PY3",
    deps = [
        "//grain/_src/python:options",
    ],
)

py_library(
    name = "prefetch",
    srcs = ["prefetch.py"],
    srcs_version = "PY3",
    deps = [
        ":options",
        ":pytree",
        "//grain/_src/core:tree_lib",
        "//grain/_src/python:options",
        "//grain/_src/python/dataset",
        "//grain/_src/python/dataset:base",
        "//grain/_src/python/dataset:stats",
        "//grain/_src/python/ipc:shared_memory_array",
        "@pypi//cloudpickle:pkg",
        "@pypi//numpy:pkg",
    ],
)

py_library(
    name = "packing_utils",
    srcs = ["packing_utils.py"],
    srcs_version = "PY3",
    deps = [
        "//grain/_src/core:tree_lib",
        "//grain/_src/python/dataset",
        "//grain/_src/python/dataset:stats",
        "//grain/_src/python/dataset/transformations:packing",
        "//grain/_src/python/dataset/transformations:packing_concat_then_split",
        "@pypi//numpy:pkg",
    ],
)

py_library(
    name = "dataset",
    srcs = ["dataset.py"],
    srcs_version = "PY3",
    deps = [
        ":batch",
        ":checkpoint",
        ":packing_utils",
        ":prefetch",
        ":random_map",
        "//grain/_src/core:transforms",
        "//grain/_src/python:options",
        "//grain/_src/python/dataset",
        "//grain/_src/python/dataset:base",
        "//grain/_src/python/dataset:stats",
    ],
)

py_library(
    name = "device_put",
    srcs = ["device_put.py"],
    srcs_version = "PY3",
    deps = [
        ":batch",
        ":dataset",
        "//grain/_src/python/dataset",
    ],
)
