# SPDX-License-Identifier: BSD-3-Clause
import numpy as np
import pytest

import chrono_compute as cc


@cc.struct
class Inner:
    weight: cc.float64 = cc.float64()
    scale: float = 0.0


@cc.struct
class Particle:
    position: cc.vec3 = cc.vec3()
    charge: cc.float16 = cc.float16()
    mass: cc.float64 = cc.float64()
    inner: Inner = Inner()
    flag: cc.uint8 = cc.uint8()


@cc.struct
class Spring:
    stiffness: cc.float32
    rest: cc.float32


KERNELS = """
#include "chrono_compute/runtime/types/ArrayView.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void Push(uniform ArrayView<Particle> particles, uniform Particle extra, uniform float step)
{
    particles[0].position += float3(step);
    particles[0].inner.weight = particles[0].mass + extra.mass;
    particles[1] = extra;
}
"""


@pytest.fixture(scope="module")
def module() -> cc.Module:
    return cc.Module(KERNELS, structs=[Particle])


def test_lays_out_struct_classes_like_slang() -> None:
    dtype = cc.DataType(Particle)
    offsets = [member.offset for member in dtype.fields]

    assert offsets == [0, 12, 16, 24, 36]
    assert dtype.size == 40
    assert cc.DataType(Inner).size == 16
    assert dtype.name == "Particle"
    assert dtype.fields[0].dtype is cc.vec3
    assert dtype.fields[3].dtype is Inner


def test_starts_instances_at_zero_and_takes_fields_by_keyword() -> None:
    particle = Particle(position=[1, 2, 3], inner=Inner(scale=0.5))

    assert particle.position == [1, 2, 3]
    assert particle.mass == 0.0
    assert particle.flag == 0
    assert particle.inner == Inner(weight=0, scale=0.5)
    assert particle != Particle()
    assert repr(Inner()) == "Inner(weight=0.0, scale=0.0)"

    with pytest.raises(TypeError):
        Particle(velocity=[0, 0, 0])  # type: ignore[call-arg]


def test_starts_omitted_fields_at_their_defaults() -> None:
    @cc.struct
    class Joint:
        axis: cc.vec3 = cc.vec3(0, 0, 1)
        limit: cc.float32

    joint = Joint(limit=2)
    joint.axis[0] = 5

    assert Joint(limit=2).axis == [0, 0, 1]
    assert Joint().limit == 0.0  # type: ignore[call-arg]


def test_reads_fields_as_values_and_plain_numbers() -> None:
    particle = Particle(position=(1, 2, 3), mass=2.5)

    assert type(particle.position) is cc.vec3
    assert type(particle.mass) is float
    assert type(Particle.position) is cc.vec3
    assert repr(particle).startswith("Particle(position=vec3([1.0, 2.0, 3.0]), charge=0.0")


def test_converts_assigned_fields_through_their_class() -> None:
    particle = Particle()

    particle.position = (4, 5, 6)
    particle.charge = 0.1

    assert particle.position == cc.vec3(4, 5, 6)
    assert particle.charge == float(np.float16(0.1))
    with pytest.raises(cc.ArgumentError, match="vec3 takes 3 components"):
        particle.position = (1, 2)
    with pytest.raises(cc.ArgumentError, match="uint8 can't hold 300"):
        Particle(flag=300)


def test_round_trips_arrays_of_instances(device: cc.Device) -> None:
    particles = [Particle(mass=2.5, inner=Inner(weight=1)), Particle(position=[4, 5, 6], flag=7)]

    array = cc.array(particles, dtype=Particle, device=device)

    assert array.dtype is Particle
    assert array.list() == particles
    assert isinstance(array.list()[0].inner, Inner)
    assert type(array.list()[1].position) is cc.vec3
    assert array.numpy()["flag"].tolist() == [0, 7]


def test_fills_arrays_with_one_instance(device: cc.Device) -> None:
    spring = Spring(stiffness=10, rest=0.5)

    assert cc.full(3, spring, dtype=Spring, device=device).list() == [spring] * 3
    assert cc.zeros(1, dtype=Spring, device=device).list() == [Spring(stiffness=0, rest=0)]


def test_launches_kernels_on_struct_arrays_and_values(module: cc.Module, device: cc.Device) -> None:
    particles = cc.array(
        [Particle(position=[1, 2, 3], mass=2.5), Particle()], dtype=Particle, device=device
    )
    extra = Particle(mass=4, flag=9, inner=Inner(scale=1.5))

    cc.launch(module.get_kernel("Push"), 1, inputs=[particles, extra, 0.5])

    moved = Particle(position=[1.5, 2.5, 3.5], mass=2.5, inner=Inner(weight=6.5))
    assert particles.list() == [moved, extra]


def test_rejects_instances_of_another_struct(module: cc.Module, device: cc.Device) -> None:
    particles = cc.zeros(2, dtype=Particle, device=device)

    with pytest.raises(cc.ArgumentError):
        cc.launch(
            module.get_kernel("Push"), 1, inputs=[particles, Spring(stiffness=0, rest=0), 0.5]
        )
    with pytest.raises(cc.ArgumentError):
        cc.launch(module.get_kernel("Push"), 1, inputs=[particles, 1.0, 0.5])


def test_builds_classes_for_structs_declared_in_slang(device: cc.Device) -> None:
    module = cc.Module(
        """
#include "chrono_compute/runtime/types/ArrayView.h"

struct Pose
{
    float3 origin;
    int id;
};

[shader("compute")]
[numthreads(1, 1, 1)]
void Mark(uniform ArrayView<Pose> poses)
{
    poses[0].id = 3;
}
"""
    )
    dtype = module.get_kernel("Mark").parameters[0].type.dtype
    poses = cc.zeros(1, dtype=dtype, device=device)

    cc.launch(module.get_kernel("Mark"), 1, inputs=[poses])
    pose = poses.list()[0]

    assert dtype.__name__ == "Pose"
    assert pose.id == 3
    assert pose.origin == cc.vec3()
    assert type(pose) is dtype
