# ADR-0002: Generic resource states and name-keyed random streams
Decision: all disruptions are `Constraint`s on `StatefulResource` (min capacity, product productivity); every random draw comes from
a stream keyed by (seed, replication, purpose, entity id) so scenarios share draws (CRN). Volume changes use nested thinning.
Consequence: stable entity ids are part of the contract; tie-breaks must be deterministic.
