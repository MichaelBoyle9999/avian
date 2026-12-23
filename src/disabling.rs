//! Support for every [disabling component](bevy::ecs::entity_disabling) registered in the [`World`],
//! not just Bevy's own [`Disabled`].
//!
//! An entity is disabled while it has at least one disabling component, so physics takes an entity out
//! of the simulation when it gets its first one, and puts it back only when it loses its last one.
//!
//! Like Bevy's default query filters, this only sees the disabling components that were registered
//! before the physics plugins were added.

use bevy::{
    ecs::{
        archetype::Archetype,
        change_detection::Tick,
        component::{ComponentId, Components},
        entity_disabling::DefaultQueryFilters,
        event::EntityComponentsTrigger,
        query::{FilteredAccess, QueryFilter, WorldQuery},
        storage::{Table, TableRow},
        system::{IntoObserverSystem, SystemParam},
        world::unsafe_world_cell::UnsafeWorldCell,
    },
    prelude::*,
};

#[cfg(doc)]
use bevy::ecs::entity_disabling::Disabled;

/// A lifecycle event of an entity's components, such as [`Add`] or [`Remove`].
pub(crate) trait LifecycleEvent:
    EntityEvent + for<'a> Event<Trigger<'a> = EntityComponentsTrigger<'a>>
{
}

impl<E> LifecycleEvent for E where
    E: EntityEvent + for<'a> Event<Trigger<'a> = EntityComponentsTrigger<'a>>
{
}

/// Allows a query to contain disabled entities, whichever disabling components they have.
///
/// This is like [`Allow`](bevy::ecs::query::Allow) for every registered disabling component.
pub struct AllowDisabled;

// SAFETY: `update_component_access` only adds archetypal access, and no component is accessed.
unsafe impl WorldQuery for AllowDisabled {
    type Fetch<'w> = ();
    type State = Vec<ComponentId>;

    fn shrink_fetch<'wlong: 'wshort, 'wshort>(_: Self::Fetch<'wlong>) -> Self::Fetch<'wshort> {}

    #[inline]
    unsafe fn init_fetch(_: UnsafeWorldCell, _: &Self::State, _: Tick, _: Tick) {}

    const IS_DENSE: bool = true;

    #[inline]
    unsafe fn set_archetype(_: &mut (), _: &Self::State, _: &Archetype, _: &Table) {}

    #[inline]
    unsafe fn set_table(_: &mut (), _: &Self::State, _: &Table) {}

    fn update_component_access(disabling: &Self::State, access: &mut FilteredAccess) {
        for &id in disabling {
            access.access_mut().add_archetypal(id);
        }
    }

    fn init_state(world: &mut World) -> Self::State {
        disabling_ids(world)
    }

    // The disabling components can't be read from `Components` alone,
    // so a query can't be transmuted to one with this filter.
    fn get_state(_: &Components) -> Option<Self::State> {
        None
    }

    fn matches_component_set(_: &Self::State, _: &impl Fn(ComponentId) -> bool) -> bool {
        true
    }
}

// SAFETY: No component is accessed.
unsafe impl QueryFilter for AllowDisabled {
    const IS_ARCHETYPAL: bool = true;

    #[inline(always)]
    unsafe fn filter_fetch(
        _: &Self::State,
        _: &mut Self::Fetch<'_>,
        _: Entity,
        _: TableRow,
    ) -> bool {
        true
    }
}

fn disabling_ids(world: &World) -> Vec<ComponentId> {
    world
        .get_resource::<DefaultQueryFilters>()
        .map(|filters| filters.disabling_ids().collect())
        .unwrap_or_default()
}

/// Tells whether a lifecycle event leaves an entity disabled.
#[derive(SystemParam)]
pub(crate) struct Disabling<'w, 's> {
    filters: Option<Res<'w, DefaultQueryFilters>>,
    archetypes: Query<'w, 's, &'static Archetype, AllowDisabled>,
}

impl Disabling<'_, '_> {
    /// Returns `true` if the `entity` has a disabling component besides the `removed` ones.
    pub fn remains_without(&self, entity: Entity, removed: &[ComponentId]) -> bool {
        self.archetypes.get(entity).is_ok_and(|archetype| {
            self.filters
                .iter()
                .flat_map(|filters| filters.disabling_ids())
                .any(|id| archetype.contains(id) && !removed.contains(&id))
        })
    }
}

/// The disabling components that physics observes.
#[derive(Resource, Debug, PartialEq)]
struct ObservedDisabling(Vec<ComponentId>);

pub(crate) trait DisablingAppExt {
    /// Adds an observer that watches every registered disabling component,
    /// in addition to the components in `B`.
    fn add_disabling_observer<E: LifecycleEvent, B: Bundle, M>(
        &mut self,
        observer: impl IntoObserverSystem<E, B, M>,
    ) -> &mut Self;

    /// Panics if a disabling component was registered too late for physics to observe it.
    fn assert_disabling_components_observed(&self);
}

impl DisablingAppExt for App {
    fn add_disabling_observer<E: LifecycleEvent, B: Bundle, M>(
        &mut self,
        observer: impl IntoObserverSystem<E, B, M>,
    ) -> &mut Self {
        let world = self.world_mut();
        let ids = disabling_ids(world);
        world.get_resource_or_insert_with(|| ObservedDisabling(ids.clone()));
        world.spawn(Observer::new(observer).with_components(ids));
        self
    }

    fn assert_disabling_components_observed(&self) {
        let world = self.world();
        if let Some(ObservedDisabling(observed)) = world.get_resource() {
            assert_eq!(
                *observed,
                disabling_ids(world),
                "disabling components should be registered before the physics plugins are added, \
                 so that physics observes them",
            );
        }
    }
}

#[cfg(all(test, feature = "default-collider"))]
mod tests {
    use super::*;
    use crate::{
        collider_tree::{ColliderTreeProxyKey, ColliderTrees},
        dynamics::solver::{joint_graph::JointGraph, solver_body::SolverBody},
        prelude::*,
    };
    use bevy::{ecs::entity_disabling::Disabled, time::TimeUpdateStrategy};
    use core::time::Duration;

    #[derive(Component)]
    struct Paused;

    fn app_registering_paused() -> App {
        let mut app = App::new();
        app.register_disabling_component::<Paused>();
        add_physics(&mut app);
        app.finish();
        app
    }

    fn add_physics(app: &mut App) {
        app.add_plugins((
            MinimalPlugins,
            TransformPlugin,
            PhysicsPlugins::default(),
            bevy::asset::AssetPlugin::default(),
            #[cfg(feature = "collider-from-mesh")]
            bevy::mesh::MeshPlugin,
            #[cfg(feature = "bevy_scene")]
            bevy::scene::ScenePlugin,
        ))
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f32(
            1.0 / 60.0,
        )));
    }

    fn body(x: Scalar) -> impl Bundle {
        #[cfg(feature = "2d")]
        let (position, collider) = (Vector::new(x, 0.0), Collider::rectangle(1.0, 1.0));
        #[cfg(feature = "3d")]
        let (position, collider) = (Vector::new(x, 0.0, 0.0), Collider::cuboid(1.0, 1.0, 1.0));
        (RigidBody::Dynamic, collider, Position(position))
    }

    fn overlapping_bodies(app: &mut App) -> [Entity; 2] {
        let bodies = [0.0, 0.9].map(|x| app.world_mut().spawn(body(x)).id());
        update_twice(app);
        bodies
    }

    fn update_twice(app: &mut App) {
        app.update();
        app.update();
    }

    fn simulated(app: &App, entity: Entity) -> bool {
        let entity = app.world().entity(entity);
        let has_solver_body = entity.contains::<SolverBody>();
        let in_tree =
            *entity.get::<ColliderTreeProxyKey>().unwrap() != ColliderTreeProxyKey::PLACEHOLDER;
        assert_eq!(has_solver_body, in_tree);
        in_tree
    }

    fn contacts(app: &App, entity: Entity) -> usize {
        app.world()
            .resource::<ContactGraph>()
            .contact_edges_with(entity)
            .count()
    }

    fn proxies(app: &App) -> usize {
        app.world()
            .resource::<ColliderTrees>()
            .iter_trees()
            .map(|tree| tree.proxies.len())
            .sum()
    }

    #[test]
    fn a_registered_disabling_component_takes_a_body_out_of_the_simulation() {
        let mut app = app_registering_paused();
        let [first, second] = overlapping_bodies(&mut app);
        assert!(simulated(&app, first));
        assert_eq!(contacts(&app, second), 1);

        app.world_mut().entity_mut(first).insert(Paused);

        assert!(!simulated(&app, first));
        assert_eq!(contacts(&app, second), 0);
        assert_eq!(proxies(&app), 1);
        update_twice(&mut app);

        app.world_mut().entity_mut(first).remove::<Paused>();

        assert!(simulated(&app, first));
        assert_eq!(proxies(&app), 2);
        update_twice(&mut app);
        assert_eq!(contacts(&app, second), 1);
    }

    #[test]
    fn a_body_returns_only_when_its_last_disabling_component_is_removed() {
        let mut app = app_registering_paused();
        let [first, _] = overlapping_bodies(&mut app);
        app.world_mut().entity_mut(first).insert((Paused, Disabled));

        app.world_mut().entity_mut(first).remove::<Paused>();
        assert!(!simulated(&app, first));
        app.world_mut().entity_mut(first).insert(Paused);
        app.world_mut().entity_mut(first).remove::<Disabled>();
        assert!(!simulated(&app, first));
        update_twice(&mut app);

        app.world_mut().entity_mut(first).remove::<Paused>();
        assert!(simulated(&app, first));
        assert_eq!(proxies(&app), 2);

        app.world_mut().entity_mut(first).insert((Paused, Disabled));
        app.world_mut()
            .entity_mut(first)
            .remove::<(Paused, Disabled)>();
        assert!(simulated(&app, first));
        assert_eq!(proxies(&app), 2);
        update_twice(&mut app);
    }

    #[test]
    fn despawning_a_disabled_body_leaves_nothing_behind() {
        let mut app = app_registering_paused();
        let [first, _] = overlapping_bodies(&mut app);
        app.world_mut().entity_mut(first).insert((Paused, Disabled));

        app.world_mut().despawn(first);

        assert_eq!(proxies(&app), 1);
        update_twice(&mut app);
    }

    #[test]
    fn a_joint_returns_once_when_its_last_disabling_component_is_removed() {
        let mut app = app_registering_paused();
        let [first, second] = overlapping_bodies(&mut app);
        let joint = app.world_mut().spawn(FixedJoint::new(first, second)).id();
        let joints = |app: &App| {
            app.world()
                .resource::<JointGraph>()
                .joints_of(first)
                .count()
        };
        assert_eq!(joints(&app), 1);

        app.world_mut().entity_mut(joint).insert((Paused, Disabled));
        assert_eq!(joints(&app), 0);
        app.world_mut().entity_mut(joint).remove::<Paused>();
        assert_eq!(joints(&app), 0);
        app.world_mut().entity_mut(joint).insert(Paused);
        app.world_mut()
            .entity_mut(joint)
            .remove::<(Paused, Disabled)>();
        assert_eq!(joints(&app), 1);
        update_twice(&mut app);
    }

    #[test]
    #[should_panic(expected = "registered before the physics plugins")]
    fn a_disabling_component_registered_after_physics_is_rejected() {
        let mut app = App::new();
        add_physics(&mut app);
        app.register_disabling_component::<Paused>();
        app.finish();
    }
}
