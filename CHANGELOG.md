# Changelog

## [1.1.1](https://github.com/It4innovations/VISTLabel/compare/v1.1.0...v1.1.1) (2026-12-08)


### Bug Fixes

* refresh masks rewritten by propagation on already visited frames ([0a3c9cd](https://github.com/It4innovations/VISTLabel/commit/0a3c9cd838f7a2bdfa443469417e18fc3a0caddd))

## 1.1.0 (2026-12-03)

### Features

* add project download and import ([49ea0dc](https://github.com/It4innovations/VISTLabel/commit/49ea0dc00437144dbe7f29ef52db59579947357c))
* show the version and commit in the header ([c3fedef](https://github.com/It4innovations/VISTLabel/commit/c3fedef31a9baada83409f2980a71a90f65b01f2))
* add Shift+D to toggle every object on the frame ([1954c08](https://github.com/It4innovations/VISTLabel/commit/1954c0844353dbf1717b5951bbdceebb915d9338))
* overwrite masks in the propagated range by default, hand-edited and deactivated ones included; `POST /propagate` keeps them with `overwrite_manual_masks: false` ([addf0e0](https://github.com/It4innovations/VISTLabel/commit/addf0e0a24c33f6158102c180f9a94eecbcfefbc))

### Bug Fixes

* keep the mask of a deactivated object on brush strokes ([0f22a89](https://github.com/It4innovations/VISTLabel/commit/0f22a893264f64f85bb26a835341e208e1acfe77))
