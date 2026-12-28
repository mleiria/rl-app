package pt.wargame;

/**
 * Immutable baseline traits characterizing a {@link Nation}'s political regime and strategic
 * disposition throughout a wargame simulation.
 *
 * @param governance            description of the nation's government system (e.g., {@code "Democratic"}, {@code "Authoritarian"})
 * @param aggression            static aggression propensity rating
 * @param willingnessToUseForce static propensity rating for resorting to military force
 * @see Nation
 * @see DynamicAttributes
 */
public record StaticAttributes(String governance, int aggression, int willingnessToUseForce) {
}
