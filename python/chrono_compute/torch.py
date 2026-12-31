# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch.autograd.function import once_differentiable

from ._chrono_compute import Device, Tape, array, from_dlpack

ArrayFunction = Callable[..., array | Sequence[array]]


def differentiable(
    function: ArrayFunction, device: Device | str | None = None
) -> Callable[..., Any]:
    def call(*arguments: Any) -> Any:
        tensors = [argument for argument in arguments if isinstance(argument, torch.Tensor)]
        if not tensors:
            raise TypeError("A differentiable function needs at least one tensor")

        results = _TapedFunction.apply(function, device, tensors[0].device, *arguments)
        return results[0] if len(results) == 1 else results

    return call


class _TapedFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        context: Any,
        function: ArrayFunction,
        device: Device | str | None,
        tensor_device: torch.device,
        *arguments: Any,
    ) -> tuple[torch.Tensor, ...]:
        needs_grad = context.needs_input_grad[-len(arguments) :]
        inputs = [
            _to_array(argument, device, needs) if isinstance(argument, torch.Tensor) else argument
            for argument, needs in zip(arguments, needs_grad, strict=True)
        ]
        context.tape = Tape()
        if any(needs_grad):
            with context.tape:
                results = function(*inputs)
        else:
            results = function(*inputs)

        outputs = [results] if isinstance(results, array) else list(results)
        tensors = tuple(_to_tensor(output, tensor_device) for output in outputs)
        context.inputs = inputs
        context.outputs = outputs
        context.input_devices = [getattr(argument, "device", None) for argument in arguments]
        context.mark_non_differentiable(
            *(
                tensor
                for tensor, output in zip(tensors, outputs, strict=True)
                if not output.requires_grad
            )
        )
        context.save_for_backward(
            *(argument for argument in arguments if isinstance(argument, torch.Tensor)), *tensors
        )
        return tensors

    @staticmethod
    @once_differentiable
    def backward(context: Any, *output_grads: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        _require_unchanged(context)
        context.tape.zero()
        for value in context.inputs:
            if isinstance(value, array) and value.grad is not None:
                value.grad.zero()

        context.tape.backward(
            grads={
                output: from_dlpack(grad, dtype=output.dtype, device=output.device)
                for output, grad in zip(context.outputs, output_grads, strict=True)
                if output.requires_grad
            }
        )
        input_grads = [
            _to_tensor(value.grad, device).clone()
            if isinstance(value, array) and value.grad is not None
            else None
            for value, device in zip(context.inputs, context.input_devices, strict=True)
        ]
        return (None, None, None, *input_grads)


def _require_unchanged(context: Any) -> None:
    context.saved_tensors  # noqa: B018


def _to_array(tensor: torch.Tensor, device: Device | str | None, requires_grad: bool) -> array:
    values = from_dlpack(tensor.detach(), device=device)
    return values.with_grad() if requires_grad else values


def _to_tensor(values: array, device: torch.device) -> torch.Tensor:
    if device.type == "cpu":
        return torch.from_numpy(values.numpy())
    return torch.from_dlpack(values).to(device)
