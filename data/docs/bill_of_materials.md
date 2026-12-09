# Bills of Materials

A bill of materials, or BOM, lists every component needed to build a product. Each line has a part number, a description, a quantity, and a revision. A parent item is an assembly, and its child items are the parts that go into it. Large products have several levels, because an assembly can contain smaller assemblies.

A where-used lookup answers the opposite question from a BOM. Starting from one component, it lists every parent assembly that uses that component. Where-used lookups are the fastest way to find out how many products would be affected if a component is discontinued or its price changes.

Common BOM data problems include duplicate part numbers, missing quantities, quantities entered in the wrong unit, and children that point to an obsolete revision. Comparing a manufacturer's BOM against the internal BOM line by line is a standard way to catch mismatches before production starts.
