# Changelog

## [1.2.0](https://github.com/It4innovations/VISTLabel/compare/v1.1.1...v1.2.0) (2026-12-16)


### Features

* announce a newer VISTLabel release on the Projects page ([e0f41b3](https://github.com/It4innovations/VISTLabel/commit/e0f41b37d46b05a34baa74827e2a48747997b221))
* derive the propagation direction from the end frame ([5064d30](https://github.com/It4innovations/VISTLabel/commit/5064d307f2dbfff12432a66e8ad185475858b907))
* list installation problems found at startup on the Projects page ([1af29a5](https://github.com/It4innovations/VISTLabel/commit/1af29a5a5ae08806bb4dea2b187c1b014f59942f))
* remove the Occluder control ([a4c4705](https://github.com/It4innovations/VISTLabel/commit/a4c4705288f549178de7041b030e4ae61e0abb2b))


### Bug Fixes

* clear the propagation status when the request is refused ([83cbbff](https://github.com/It4innovations/VISTLabel/commit/83cbbffa8070bbd86d6aa1972da2d74a4262c10d))
* reject propagation whose end frame lies against the direction ([0ed3949](https://github.com/It4innovations/VISTLabel/commit/0ed394901039419adcd2b90c6a6397ab3526a91b))
* stop offering the fake backend and default to SAM 3 ([96799ec](https://github.com/It4innovations/VISTLabel/commit/96799ecc523bc29a2dc18b48f7537905da36296a))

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
