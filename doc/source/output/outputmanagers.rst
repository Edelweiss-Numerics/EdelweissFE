Outputmanagers
==============

.. automodule:: edelweissfe.config.outputmanagers
   :members: __doc__

.. literalinclude:: ../../../testfiles/marmot/OutputManagers/test.inp
   :language: edelweiss
   :caption: Full example: ``testfiles/marmot/OutputManagers/test.inp``

``ensight`` - Export to Ensight Gold format
-------------------------------------------

.. automodule:: edelweissfe.outputmanagers.ensight
   :members: __doc__


.. pprint:: outputmanager:ensight
    :caption: Options:

``monitor`` - Monitor quantities in the terminal
------------------------------------------------

.. automodule:: edelweissfe.outputmanagers.monitor
   :members: __doc__


.. pprint:: outputmanager:monitor
    :caption: Options:


``meshplot`` - Export to matplotlib
------------------------------------------------

.. automodule:: edelweissfe.outputmanagers.meshplot
   :members: __doc__


.. pprint:: outputmanager:meshplot
    :caption: Options:

``fractureenergyintegrator`` - Determine the fracture energy
------------------------------------------------------------

.. automodule:: edelweissfe.outputmanagers.fractureenergyintegrator
   :members: __doc__

.. pprint:: outputmanager:fractureenergyintegrator
    :caption: Options:

``plotalongpath`` - Plot a result along a line
------------------------------------------------

.. automodule:: edelweissfe.outputmanagers.plotalongpath
   :members: __doc__


.. pprint:: outputmanager:plotalongpath
    :caption: Options:

``conditionalstop`` - Conditional stop if expression becomes true
-----------------------------------------------------------------

.. automodule:: edelweissfe.outputmanagers.conditionalstop
   :members: __doc__

.. pprint:: outputmanager:conditionalstop
    :caption: Options:

``statusfile`` - Write the status of the simulation to a file
-------------------------------------------------------------

.. automodule:: edelweissfe.outputmanagers.statusfile
   :members: __doc__

.. pprint:: outputmanager:statusfile
    :caption: Options:

``meshdatatofile`` - Write the (generated) mesh data to a file
--------------------------------------------------------------

.. automodule:: edelweissfe.outputmanagers.meshdatatofile
   :members: __doc__

.. pprint:: outputmanager:meshdatatofile
    :caption: Options:

``mortarsegments`` - Write the integration segments of mortar contacts for ParaView
-----------------------------------------------------------------------------------

.. automodule:: edelweissfe.outputmanagers.mortarsegments
   :members: __doc__

.. pprint:: outputmanager:mortarsegments
    :caption: Options:


``computetimemonitor`` - Print and write compute times per increment
--------------------------------------------------------------------

.. automodule:: edelweissfe.outputmanagers.computetimemonitor
   :members: __doc__

.. pprint:: outputmanager:computetimemonitor
    :caption: Options:

``timemonitor`` - Write the model time of every increment to a file
--------------------------------------------------------------------

.. automodule:: edelweissfe.outputmanagers.timemonitor
   :members: __doc__

.. pprint:: outputmanager:timemonitor
    :caption: Options:

``restart`` - Write restart checkpoints during the analysis
-------------------------------------------------------------

.. automodule:: edelweissfe.outputmanagers.restart
   :members: __doc__

.. pprint:: outputmanager:restart
    :caption: Options:


Checkpoint file layout
~~~~~~~~~~~~~~~~~~~~~~

The layout of a checkpoint -- what is written, and how a resumed run reads it back -- lives in one
module, used by this output manager for writing and by the driver for resuming (``*restart, readFrom=``).

.. automodule:: edelweissfe.utils.checkpoint
   :members:

The state each component carries between increments is declared on the component, and packed and
unpacked by one module:

.. automodule:: edelweissfe.utils.checkpointedstate
   :members: packState, unpackState
