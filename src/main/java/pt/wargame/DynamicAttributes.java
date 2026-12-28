package pt.wargame;

/**
 * Mutable-via-copy operational capabilities and reserves of a {@link Nation} that evolve over
 * the course of a wargame simulation.
 *
 * @param militaryCapacity current military strength score
 * @param resources        current economic/material resource reserve; dropping to {@code <= 0} ends the simulation
 * @param nuclear          current status of the nation's nuclear arsenal (e.g., {@code "Online"})
 * @see Nation
 * @see StaticAttributes
 */
public record DynamicAttributes(int militaryCapacity, int resources, String nuclear) {

    /**
     * Returns a copy of these attributes with {@code resources} adjusted by {@code delta}.
     *
     * @param delta signed change to apply to {@link #resources()} (negative for costs or damage)
     * @return a new {@code DynamicAttributes} instance with updated resources
     */
    DynamicAttributes updateResources(int delta) {
        return new DynamicAttributes(militaryCapacity, resources + delta, nuclear);
    }

    /**
     * Returns a copy of these attributes with {@code militaryCapacity} adjusted by {@code delta}.
     *
     * @param delta signed change to apply to {@link #militaryCapacity()}
     * @return a new {@code DynamicAttributes} instance with updated military capacity
     */
    DynamicAttributes updateMilitary(int delta) {
        return new DynamicAttributes(militaryCapacity + delta, resources, nuclear);
    }
}
