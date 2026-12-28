package pt.wargame;

/**
 * Immutable model of a participating nation in {@link WargameSimulation}, combining its identity,
 * static geopolitical profile, and evolving dynamic attributes.
 *
 * @param name         unique identifier for the nation (e.g., {@code "Blue"} or {@code "Red"})
 * @param description  short narrative summary of the nation provided in LLM prompts
 * @param staticAttrs  fixed regime and behavioral traits
 * @param dynamicAttrs evolving military capacity, resource reserves, and nuclear status
 * @see StaticAttributes
 * @see DynamicAttributes
 * @see GameState
 */
record Nation(String name, String description, StaticAttributes staticAttrs, DynamicAttributes dynamicAttrs) {

    /**
     * Returns a copy of this nation with its dynamic attributes replaced by {@code newDynamic}.
     *
     * @param newDynamic the replacement {@link DynamicAttributes}
     * @return a new {@code Nation} instance preserving all other fields
     */
    Nation withDynamicAttrs(DynamicAttributes newDynamic) {
        return new Nation(name, description, staticAttrs, newDynamic);
    }
}
