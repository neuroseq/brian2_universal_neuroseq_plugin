"""Example projects grouped into neuron models and networks."""

# Import order preserves the existing example-project menu order.
# isort: off
from neuroseq.example_projects._registry import ExampleProjectGenerator
from neuroseq.example_projects._registry import example_projects
from brian2_universal_neuroseq_plugin.examples.registry import register_example_project
from brian2_universal_neuroseq_plugin.examples.networks.default_project import (
    default_project,
)
from brian2_universal_neuroseq_plugin.examples.networks.getting_started_project import (
    getting_started_project,
)
from brian2_universal_neuroseq_plugin.examples.networks.getting_started_project import (
    _getting_started_cellpose_data as _getting_started_cellpose_data,
)
from brian2_universal_neuroseq_plugin.examples.networks.non_linear import non_linear
from brian2_universal_neuroseq_plugin.examples.neurons.single_hh_neuron import (
    single_hh_neuron,
)
from brian2_universal_neuroseq_plugin.examples.neurons.single_adex_neuron import (
    single_adex_neuron,
)
from brian2_universal_neuroseq_plugin.examples.neurons.single_lif_neuron_many_stims import (
    single_lif_neuron_many_stims,
)
from brian2_universal_neuroseq_plugin.examples.networks.hh_neuron_with_synapses import (
    hh_neuron_with_synapses,
)
from brian2_universal_neuroseq_plugin.examples.networks.hh_neuron_with_synthetic_synapses import (
    hh_neuron_with_synthetic_synapses,
)
from brian2_universal_neuroseq_plugin.examples.networks.hh_neurons_ei_model import (
    hh_neurons_ei_model,
)
from brian2_universal_neuroseq_plugin.examples.neurons.single_lif_neuron import (
    single_lif_neuron,
)
from brian2_universal_neuroseq_plugin.examples.neurons.single_lif_neuron_without_stim import (
    single_lif_neuron_without_stim,
)
from brian2_universal_neuroseq_plugin.examples.networks.hh_neurons_with_plasticity import (
    hh_neurons_with_plasticity,
)
from brian2_universal_neuroseq_plugin.examples.networks.two_hh_neurons_with_plasticity import (
    two_hh_neurons_with_plasticity,
)
from brian2_universal_neuroseq_plugin.examples.networks.locally_connected_network import (
    locally_connected_network,
)
from brian2_universal_neuroseq_plugin.examples.neurons.pyrho_6state_chr2_project import (
    pyrho_6state_chr2_project,
)
from brian2_universal_neuroseq_plugin.examples.networks.pynn_demo_project import (
    pynn_demo_project,
)
from brian2_universal_neuroseq_plugin.examples.networks.brian2_python_model_project import (
    brian2_python_model_project,
)
from brian2_universal_neuroseq_plugin.examples.networks.pynn_demo_project import (
    _build_pynn_stim_pattern as _build_pynn_stim_pattern,
)
# isort: on

# Public alias retained for existing scripts.
hh_neuron_with_plasticity = hh_neurons_with_plasticity

__all__ = [
    "ExampleProjectGenerator",
    "example_projects",
    "register_example_project",
    "default_project",
    "getting_started_project",
    "non_linear",
    "single_hh_neuron",
    "single_adex_neuron",
    "single_lif_neuron_many_stims",
    "hh_neuron_with_synapses",
    "hh_neuron_with_synthetic_synapses",
    "hh_neurons_ei_model",
    "single_lif_neuron",
    "single_lif_neuron_without_stim",
    "hh_neurons_with_plasticity",
    "two_hh_neurons_with_plasticity",
    "locally_connected_network",
    "pyrho_6state_chr2_project",
    "pynn_demo_project",
    "brian2_python_model_project",
    "hh_neuron_with_plasticity",
]
