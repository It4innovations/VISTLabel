# Changelog

## [1.3.0](https://github.com/It4innovations/VISTLabel/compare/v1.2.0...v1.3.0) (2026-12-22)


### Features

* class-based annotation workspace with select, merge and cut tools ([f6422df](https://github.com/It4innovations/VISTLabel/commit/f6422df12fb23d7303814966434625ee47259420))
* create projects from mixed videos and images and add data later ([8715897](https://github.com/It4innovations/VISTLabel/commit/87158978c1d7a753088179e86b1f76bdb5c7959a))
* keep undo records for object merges, splits and cuts ([a7e284d](https://github.com/It4innovations/VISTLabel/commit/a7e284d4282c7683d1d6d8259765c53b3f8168ad))
* merge, split and cut objects; keep classes without objects ([2ad2ce6](https://github.com/It4innovations/VISTLabel/commit/2ad2ce6d36ab63c2474bec270d42fed47307455b))
* rework the workspace around Add, number-key tools and an object menu ([ffde87f](https://github.com/It4innovations/VISTLabel/commit/ffde87f5d98440c306791a0ca33b6c30f37ca21f))


### Bug Fixes

* adapt the class-based workspace to the v1.2.0 controls ([e3c782a](https://github.com/It4innovations/VISTLabel/commit/e3c782a6c22ce943404634aacbbb895a90686a54))
* redraw the selection outline when the zoom changes ([c9b2f46](https://github.com/It4innovations/VISTLabel/commit/c9b2f46fc257778f7802086a9e38eb095432f104))
* set the frame total of the demo project ([a8372e9](https://github.com/It4innovations/VISTLabel/commit/a8372e9becd8e68ec71822befa8296cd17b9750e))


### Documentation

* fix the comment on what a class change does to the old class ([41b3a6a](https://github.com/It4innovations/VISTLabel/commit/41b3a6ad5497d68b8519cc86853884a15b0ddb32))
* retake the Projects page screenshots ([d3f39ac](https://github.com/It4innovations/VISTLabel/commit/d3f39ac6f7d5438b86088d4bd59b60881f391bd8))
* update the guides and screenshots for the class-based workspace ([ab7f741](https://github.com/It4innovations/VISTLabel/commit/ab7f741dcbd684a1f86350c27a055c9bdac477df))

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
