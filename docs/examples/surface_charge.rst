:nosearch:

Piece of an infinitely long strip
=================================

In this example we relax a head-to-head domain wall in a small piece of an infinitely long strip.
Both ends of the simulated piece have magnetic surface charges, which do not exist in the infinite
strip. Their stray field tilts the magnetization at the ends, and pulls the domain wall towards the
closest end. This does not happen when the field of these charges is compensated with
:func:`mumaxplus.util.surface_charge_compensation`.

.. literalinclude:: ../../examples/surface_charge.py
  :language: python
  :lines: 8-

.. image:: ../images/surface_charge.png
   :align: center
   :width: 600px

Without the compensation, the domain wall moves about 60 nm towards the left end and the
magnetization tilts at both ends. With the compensation, the domain wall stays in place.
