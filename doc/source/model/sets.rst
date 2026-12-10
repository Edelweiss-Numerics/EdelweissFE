Sets
====

Currently, EdelweissFE supports nodesets and elementsets.
Since for the usage of nodesets or elementsets
in the outputmanagers or constraints
the ordering of the respective objects is of importance
they are based on a custom ordered set object.

Surfaces
--------

An element-based surface (``*surface, type=element``) is a set of element faces: each dataline names
an element set and a face number (e.g. ``S2``). As in Abaqus, several datalines may name the same face
number for different element sets, for example the faces S2 of the nose and of the shank of a
projectile meshed as two parts. The surface then takes the union of these element sets for that face
number, and the model holds this union as the element set ``<surface name>_S<face number>``.

Relevant modules:

 * ``edelweissfe.sets.orderedset``
 * ``edelweissfe.sets.nodeset``
 * ``edelweissfe.sets.elementset``

.. automodule:: edelweissfe.sets.orderedset
   :members:

.. automodule:: edelweissfe.sets.nodeset
   :members:

.. automodule:: edelweissfe.sets.elementset
   :members:
