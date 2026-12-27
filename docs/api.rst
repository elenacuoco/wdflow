API reference
=============

Trigger generation (``wdf.config``, ``wdf.processes``, ``wdf.observers``,
``wdf.structures``) needs ``py4tsa``. The analysis layer (``wdf.analysis``)
does not, except ``wdf.analysis.path_search``, ``wdf.analysis.coherent_paths`` and
the measuring of ``wdf.analysis.whitening_response``. ``wdf.analysis.flow`` needs
the ``flow`` extra (torch and zuko). ``wdf.analysis.projection_batch`` needs torch,
and a waveform library (the ``mock`` extra) for ``frequency_knots``.

Trigger generation
-------------------

wdf.config.Parameters
~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.config.Parameters
   :members:

wdf.config.defaults
~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.config.defaults
   :members:

wdf.config.constants
~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.config.constants
   :members:

wdf.processes.wdfUnitDSWorker
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.processes.wdfUnitDSWorker
   :members:

wdf.processes.wdfUnitOnline
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.processes.wdfUnitOnline
   :members:

wdf.processes.wdfUnitOffline
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.processes.wdfUnitOffline
   :members:

wdf.processes.glitch_subtraction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.processes.glitch_subtraction
   :members:

wdf.processes.noise_model
~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.processes.noise_model
   :members:

wdf.processes.census
~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.processes.census
   :members:

wdf.processes.causal_census
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.processes.causal_census
   :members:

wdf.processes.wdf
~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.processes.wdf
   :members:

wdf.processes.frame_stream
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.processes.frame_stream
   :members:

wdf.processes.BandPassDownSampling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.processes.BandPassDownSampling
   :members:

wdf.processes.zero_phase_whitening
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.processes.zero_phase_whitening
   :members:

wdf.processes.DWhitening
~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.processes.DWhitening
   :members:

wdf.processes.Whitening
~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.processes.Whitening
   :members:

wdf.processes.wavelet_energy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.processes.wavelet_energy
   :members:

wdf.processes.ar_lv_io
~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.processes.ar_lv_io
   :members:

wdf.processes.Coloring
~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.processes.Coloring
   :members:

wdf.observers.ParameterEstimationObserver
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.observers.ParameterEstimationObserver
   :members:

wdf.observers.SingleEventPrintFileObserver
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.observers.SingleEventPrintFileObserver
   :members:

wdf.observers.TrackObserver
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.observers.TrackObserver
   :members:

wdf.structures.eventPE
~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.structures.eventPE
   :members:

wdf.structures.array2SeqView
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.structures.array2SeqView
   :members:

Downstream analysis
---------------------

wdf.analysis.io
~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.io
   :members:

wdf.analysis.coefficients
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.coefficients
   :members:

wdf.analysis.event_store
~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.event_store
   :members:

wdf.analysis.metaparameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.metaparameters
   :members:

wdf.analysis.output_schema
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.output_schema
   :members:

wdf.analysis.cluster_coefficients
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.cluster_coefficients
   :members:

wdf.analysis.clustering
~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.clustering
   :members:

wdf.analysis.coincidence
~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.coincidence
   :members:

wdf.analysis.significance
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.significance
   :members:

wdf.analysis.event_significance
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.event_significance
   :members:

wdf.analysis.evaluation
~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.evaluation
   :members:

wdf.analysis.roc
~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.roc
   :members:

wdf.analysis.modes
~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.modes
   :members:

wdf.analysis.pairs
~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.pairs
   :members:

wdf.analysis.scale
~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.scale
   :members:

wdf.analysis.pixel_graph
~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.pixel_graph
   :members:

wdf.analysis.detector_graph
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.detector_graph
   :members:

wdf.analysis.network_graph
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.network_graph
   :members:

wdf.analysis.wavegram_match
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.wavegram_match
   :members:

wdf.analysis.network_statistic
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.network_statistic
   :members:

wdf.analysis.detectors
~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.detectors
   :members:

wdf.analysis.skymap
~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.skymap
   :members:

wdf.analysis.anomaly
~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.anomaly
   :members:

wdf.analysis.baseline
~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.baseline
   :members:

wdf.analysis.submission
~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.submission
   :members:

wdf.analysis.gnn
~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.gnn
   :members:

wdf.analysis.wavelets
~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.wavelets
   :members:

wdf.analysis.ridge
~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.ridge
   :members:

wdf.analysis.ridge_tracking
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.ridge_tracking
   :members:

wdf.analysis.track_reconstruction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.track_reconstruction
   :members:

wdf.analysis.track_coincidence
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.track_coincidence
   :members:

wdf.analysis.network_driver
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.network_driver
   :members:

wdf.analysis.network_events
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.network_events
   :members:

wdf.analysis.path_search
~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.path_search
   :members:

wdf.analysis.coherent_paths
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.coherent_paths
   :members:

wdf.analysis.projection
~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.projection
   :members:

wdf.analysis.projection_batch
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.projection_batch
   :members:

wdf.analysis.signal_consistency
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.signal_consistency
   :members:

wdf.analysis.whitening_response
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.whitening_response
   :members:

wdf.analysis.flow
~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.flow
   :members:

wdf.analysis.hrss
~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.hrss
   :members:

wdf.analysis.waveform_completion
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.waveform_completion
   :members:

wdf.analysis.alerts
~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.alerts
   :members:

wdf.analysis.combine
~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.combine
   :members:

wdf.analysis.pair_screen
~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.pair_screen
   :members:

wdf.analysis.local_cosine
~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.local_cosine
   :members:

wdf.analysis.dechirp
~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.dechirp
   :members:

wdf.analysis.reconstruction
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.reconstruction
   :members:

wdf.analysis.timing
~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.timing
   :members:

wdf.analysis.timing_prior
~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.timing_prior
   :members:

wdf.analysis.robust_events
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.robust_events
   :members:

wdf.analysis.background
~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.background
   :members:

wdf.analysis.injections
~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.injections
   :members:

wdf.analysis.plots
~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.plots
   :members:

wdf.analysis.report
~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.report
   :members:

wdf.analysis.review_report
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.analysis.review_report
   :members:

Simulated data
---------------
wdf.mock.waveforms
~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.mock.waveforms
   :members:

wdf.mock.dataset
~~~~~~~~~~~~~~~~

.. automodule:: wdf.mock.dataset
   :members:

wdf.mock.noise
~~~~~~~~~~~~~~~~

.. automodule:: wdf.mock.noise
   :members:

wdf.mock.real_data
~~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.mock.real_data
   :members:

wdf.mock.validation
~~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.mock.validation
   :members:

wdf.mock.benchmark
~~~~~~~~~~~~~~~~~~

.. automodule:: wdf.mock.benchmark
   :members:
