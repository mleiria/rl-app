package pt.wargame;

@FunctionalInterface
public interface ActionEffect {

    GameState apply(GameState state, String actor, String target);
}
