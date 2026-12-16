# VISTLabel user guide

VISTLabel turns any video into a segmentation dataset. You create
objects on a frame, outline them with SAM prompts and the brush, propagate
the masks through the video, review what the model produced and export the
result as a YOLO or COCO dataset.

This guide is for the people who annotate. Installing, configuring and
starting the service is covered by the `README.md` in the repository.

## Sign in

Open the VISTLabel address (by default `http://127.0.0.1:9080`) and sign in
with the application's single account. Your administrator creates it on
the server and gives you the user name and password; there is no
registration in the browser. If the page says **Account setup required**,
the account doesn't exist yet: ask your administrator to create it.

After a sign-in you land on the page you opened. A session ends after two
hours without activity (your administrator can change that), and the next
action takes you back to the sign-in page; after you sign in again it
returns you to where you were. Everything saved before stays; the one
action that ran into the ended session isn't carried out, so repeat it
after signing in. An upload that was running when the session ended has to
be started again. After several wrong passwords in a row, sign-in is blocked for a few
minutes.

Your user name and **Sign out** are in the header of the Projects page and
the Help page, and **Sign out** is at the right end of the annotation
workspace's header. Sign out on a shared computer.

![Sign-in page](images/01-sign-in.png)

## Workflow at a glance

1. [Sign in](#sign-in).
2. [Create a project](#create-a-project) from videos and images, or from
   an existing COCO or YOLO dataset, and name its classes.
3. Open it and [create an object](#create-an-object) for each thing you
   want segmented: **Add** next to its class.
4. [Segment it with point prompts](#point-prompts) and click
   **Confirm Mask**, then fix the edges with the
   [brush and eraser](#brush-and-eraser).
5. [Propagate](#propagation) the masks forwards or backwards through the
   video.
6. [Review](#review) the frames, starting with the ones in the review
   queue.
7. Optionally assign [train / val splits](#splits), then
   [export](#export) the dataset.

## Projects

The **Projects** page lists every project as a card with a thumbnail of the
first frame, its size, frame rate and frame count, and a progress bar:
blue for annotated frames, green for reviewed ones. Type in the search box
to filter the list by name. Next to the VISTLabel logo in the header is
the version this VISTLabel runs, with the commit it was installed from in
brackets (`-dirty` when its files were changed locally). Compare it with a
colleague's before you [hand a project over](#hand-a-project-to-someone-else).

When a newer VISTLabel has been released, a box at the top of the page
says so, with a **What's new** link to its release notes. To update, run
`git pull` in the VISTLabel folder, then the same `pip install -e` command
you installed it with, and restart VISTLabel. VISTLabel looks for a new
release when it starts and then once a day; it needs internet access for
that, and your administrator can switch it off (`updates.check`).

Each card has:

- a **status** list (New, In progress, Done, Archived): a label for your
  own bookkeeping. It doesn't change any annotation;
- **Delete**, which removes the whole project once you type its name to
  confirm;
- **Export**, which opens the [export dialog](#export) without opening
  the project;
- **Download**, which saves the whole project as one `.vistlabel.zip` file
  to [open in another VISTLabel](#hand-a-project-to-someone-else);
- **Open**, which opens the [annotation workspace](#annotation-workspace).

![Projects page with a project card](images/02-projects.png)

### Create a project

Click **Create project**, give it a name and pick the source.

**Videos and images.** Choose one or more files: videos (MP4, MOV, AVI,
MKV, WebM and others) and single images (JPG, PNG, BMP, TIFF, WebP), in
any mix. They play in the order you choose them in: a video adds its
frames, an image one frame. Every file is fitted to the size of the first
one, keeping its aspect ratio, with black around it where it doesn't fill
the frame.

- **Classes**: how many classes the project has, and their names and
  colors. The order is the class number in exports. **+ Add class** adds
  a row, **✕** removes one. You can change all of it later in the
  workspace's [Classes](#classes) section.
- **Resolution**: keep the native size, fit inside 1920×1080 or
  1280×720, or fit inside a custom width and height. The aspect ratio is
  kept and nothing is upscaled.
- **Frames**: keep every frame, keep every *n*th frame (frames 0, n, 2n,
  ... of each video) or resample to a target frame rate. The target frame
  rate works only for a single video and must not exceed its own.
- **Playback frames per second** sets how fast a project made only of
  images plays. With a video among the files, the video's frame rate is
  used.

A single video is re-encoded once at upload when an option changes it,
and the card notes what it was converted from. Several files are always
combined into one video for the project. You can
[add more videos or images](#add-videos-or-images) to the project later.

**COCO or YOLO dataset (.zip).** The images become the project's frames,
one image per frame, in filename order, played back at the frame rate you
set. Masks and polygons become masks; box-only annotations become
rectangle masks you can refine with SAM. A dataset with both train and val
keeps that split as [split ranges](#splits). Use **Keep every nth image**
to thin a large dataset. Anything that couldn't be imported is listed
after the import.

**VISTLabel project (.vistlabel.zip).** A project saved with **Download**,
see [Hand a project to someone else](#hand-a-project-to-someone-else).

Uploads show a progress bar and can be cancelled.

![Create project dialog with a video and two classes](images/03-create-project.png)

![Projects page after the upload, with the new project card](images/04-projects-after-upload.png)

### Hand a project to someone else

To let a colleague annotate a project in their own VISTLabel:

1. Click **Download** on the project's card. The browser saves
   `<project name>.vistlabel.zip`. It holds the video, the classes and
   objects, every frame's masks and review state, the splits and the
   propagation runs. It leaves out what VISTLabel rebuilds by itself
   (decoded frames, thumbnails) and the dataset exports.
2. Send the file however you share large files. It is about as big as the
   video.
3. Your colleague clicks **Import project** on their Projects page (or
   **Create project** and the source **VISTLabel project**), chooses the
   file and clicks **Create Project**. Leaving the name empty keeps the
   project's name.

The project opens exactly as it was saved. A propagation that was still
running at the download comes back as an interrupted run that can be
[resumed](#propagation).

To get the finished work back, your colleague downloads the project the
same way and you import their file. An import never replaces a project:
it is always added as a new one, and VISTLabel tells you when the project
it was made from is still on your list. Check the new one, then delete the
old one. Two people annotating copies of one project at the same time
can't merge their work, so hand a project over rather than sharing it.

Import from the same VISTLabel version as far as possible: after the
import VISTLabel says when the file came from a different version. A
project saved by a newer VISTLabel than yours may refuse to open, and the
message then says to update.

## Annotation workspace

The workspace has four areas:

- the **header**: back to Projects, undo and redo, frame navigation and
  playback, the segmentation **Backend** and the project **Status**, then
  **Add data**, **Export**, **Runs**, **Auto**, **Help**, **Sign out**
  and the theme button;
- the **tool rail** on the left, one tool per number key:
  **1** Select, **2** add / remove points (+/−), **3** brush / eraser,
  **4** Cut and **5** axis hint. The small number on each button is its
  key;
- the **frame** in the middle, with the action bar and a status line
  under it. The status line reports what each action did, or why it
  couldn't;
- the **side panel** on the right, with the Objects, Review, Queue and
  Splits tabs and the Appearance settings.

Everything you change is saved as you go. There is no Save button; only a
mask made by [clicking points](#point-prompts) waits for **Confirm Mask**.

![Annotation workspace: header, tool rail, frame, action bar and side panel](images/05-workspace-empty.png)

### Frames and playback

Use the arrow buttons or <kbd>←</kbd> / <kbd>→</kbd> to step through
frames, drag the slider, or type a frame number. **Play** (<kbd>Space</kbd>)
plays forwards at ¼× to 2× of the video's frame rate and stops at the last
frame. Clicking the frame, navigating or using an editing shortcut stops
playback first, so an edit always lands on the frame you see.

VISTLabel remembers the last frame and the selected object per project and
reopens there.

### Add videos or images

**Add data** in the header adds more videos or images to the project. They
are appended after the last frame and fitted into the project's frame
size, the same way as when [creating a project](#create-a-project).
**Keep every n-th video frame** thins the videos you add. Existing frames,
their masks, review states and splits stay as they are. Wait for a running
propagation or export to finish first: VISTLabel refuses to add data while
a job of the project is running.

![Add videos or images dialog](images/20-add-data.png)

### Appearance

- **Brush / eraser size** sets the brush radius. <kbd>Shift</kbd> + mouse
  wheel over the frame changes it too.
- **Mask opacity** sets how strongly masks are drawn over the frame.
- **Show bounding boxes** draws each object's box and class, exactly as a
  bounding-box export would write it.
- **Zoom** scales the frame. <kbd>Ctrl</kbd> + mouse wheel over the frame
  zooms around the pointer.

These settings only change what you see. Nothing in them is saved into the
annotations.

## Objects and classes

An **object** is one instance tracked through the video, such as one
pipette. Its **class** is the name it's exported under, such as
`pipette`. Several objects can share a class.

### Classes

The **Classes** section at the top of the **Objects** tab lists the
project's classes. The number in front of each class is its class id in
YOLO and COCO exports. A class stays in the list even when no object uses
it.

- Type a name under the list and press **+ Add class** (or
  <kbd>Enter</kbd>) to add a class.
- The color square sets the class's color on the frame.
- **Add** [creates a new object](#create-an-object) of the class.
- **↑ / ↓** move a class, which renumbers it in every later export.
- Edit the name and press <kbd>Enter</kbd> to rename the class for all its
  objects. Renaming it to another class's name offers to merge the two.
- **Merge** moves every object of the class into another class you pick.
  The other class keeps its place in the order.
- **✕** deletes the class with all its objects and their masks after you
  confirm. Undo brings them back. A class with a locked object can't be
  deleted.

### Create an object

Press **Add** next to the object's class. The new object is selected
straight away and the add / remove points tool (<kbd>2</kbd>) is picked,
so you can [click it in the frame](#point-prompts), or switch to the
[brush](#brush-and-eraser) (<kbd>3</kbd>) and paint it. Press **Add**
again for every further object, also of the same class.

The **Objects** list shows the objects on the current frame, the selected
ones, and new objects that don't have a mask yet. **Show N not on this
frame** under the list shows the rest. Click an object to select it,
<kbd>Shift</kbd>+click to add it to the selection. Each row shows the
object's state on this frame: `visible`, `partially_occluded` (the mask
has several separate parts), `fully_occluded` (empty) or `inactive`.
Hover over the name to see why a frame was flagged for review.

### Select tool and the object menu

With the **Select** tool (<kbd>1</kbd>), click a mask in the frame to
select its object, <kbd>Shift</kbd>+click to add more objects to the
selection, or click an empty spot to clear it. <kbd>Esc</kbd> clears it
too.

Right click a mask to open the **object menu**. Its first item depends on
the selection:

- **Split into parts** with one object selected whose mask has separate
  parts on this frame;
- **Merge N objects** with two or more objects of the same class selected.

Under it are the project's classes: picking one moves every selected
object to that class, on every frame. The **Class ▾** button in an
object's row opens the same menu for that object.

![Object menu of an object with two parts: Split into parts, then the classes](images/21-object-menu.png)

### Merge, split and cut

- **Merge** (<kbd>J</kbd>, or the **Merge** button above the object list)
  joins the selected objects of one class into the first selected one, on
  every frame: their masks become one mask, and the other objects leave
  the project. Use it when one thing ended up as two objects, for example
  after a propagation lost it and you created it anew.
- **Split into parts** turns the separate parts of the selected object's
  mask on the current frame into separate objects of the same class. The
  largest part stays with the object.
- The **Cut** tool (<kbd>4</kbd>): drag a line across a mask to cut it in
  two. Each piece becomes its own object, as with Split. <kbd>Esc</kbd>
  cancels a line you are drawing.

[Undo](#undo-and-redo) reverts a merge, a split or a cut.

### Per-frame controls

These act on the current frame only:

- **Deactivate / Activate** (<kbd>D</kbd>) takes the object off this
  frame and out of its export, for example when it has left the view. The
  mask is kept, so **Activate** restores it exactly. A propagation run
  over the frame replaces it with the propagated mask.
- <kbd>Shift</kbd>+<kbd>D</kbd> deactivates every object on this frame
  at once, for example to propagate only the one you activate again. When
  no object is active, it activates them all.

### Object-wide controls

These act on the object on every frame:

- **Class ▾** opens the list of the project's classes; picking one moves
  the object to that class on every frame.
- **Lock / Unlock**: a locked object can't be deleted, neither on its own
  nor with its class. You can still edit and deactivate it.
- **Delete** removes the object and its masks from the whole project after
  you confirm. <kbd>Delete</kbd> does the same for every selected object.
  With only locked objects selected, it removes just their masks on the
  current frame.
  [Undo](#undo-and-redo) brings a deleted object back.

## Segmenting with SAM

### Choose a backend

The **Backend** list in the header picks the model behind the point
prompts, text search and propagation:

| Backend | Point prompts | Text search | Propagation | Auto |
| --- | --- | --- | --- | --- |
| SAM 2.1 | yes | no | yes | no |
| SAM 3 | yes | yes | yes | no |
| YOLO + SAM | no | no | yes | yes |
| Fake Backend | yes | no | yes | no |

SAM 3 keeps only one of its two models in GPU memory, one for text search
and one for points and propagation. The first request after you switch
between them reloads the model, so it takes noticeably longer.

The Fake Backend draws simple synthetic masks. It's for testing VISTLabel
without a GPU, not for real annotation, so it's listed only where the
administrator has turned it on. A backend that isn't installed or
configured is shown disabled, with the reason. Buttons that the selected
backend can't serve are disabled too, and their tooltip says why. Ask your
administrator to enable a backend.

### Point prompts

1. Select an object, or [create one](#create-an-object) with **Add**.
2. Pick **Add / remove points** (<kbd>2</kbd>) and left click on the
   object. The model returns a mask, drawn over the frame, and the status
   line shows its score.
3. Left click more points to grow the mask, or right click on areas that
   must not be included. Each click refines the same mask.
4. Click **Confirm Mask** (<kbd>Enter</kbd>) to save it as the object's
   mask on this frame. The object stays selected. **Refuse Mask**
   (<kbd>Esc</kbd>) discards the clicks instead, and the object keeps the
   mask it had.

Nothing is saved until you confirm: moving to another frame or object
discards the clicked mask, and a propagation won't start while one is
waiting. A confirmed mask replaces the object's previous mask on this
frame. Clicking with nothing selected doesn't make an object: press
**Add** next to a class first.

![Mask made by a point prompt, waiting for Confirm Mask (Fake Backend)](images/06-point-prompt.png)

### Several visible parts

When something covers the middle of an object, such as fingers over a
pipette, the object shows up as separate visible parts. Left click a
point on **every** visible part before you click **Confirm Mask**: the
mask then holds all the parts as one object, and the area between them
stays unlabelled. To add a part to a mask you already confirmed, paint it
with the [brush](#brush-and-eraser); new clicks would replace the whole
mask.

Mark every visible part before you propagate. A single part that ends up
under whatever covers the object is often lost for the rest of the
video, while one point per part tracks through the occlusion. If the
parts are really separate objects, [Split into parts](#merge-split-and-cut)
makes them that.

![An object with two visible parts (partially_occluded) and the finger covering it](images/09-occlusion-multipart.png)


### Find objects by description

With **SAM 3** selected, type a description such as `pipette` into
**Find objects by description** and click **Find in this frame** (or press
<kbd>Enter</kbd>). Pick one of the matching instances, confirm or correct
its class, and click **Accept as new object**. Changing frames or backends
discards the matches.

### Automatic pre-annotation

**Auto** in the header runs a detector (YOLO + SAM) on the frames you list,
for example `0-99, 150`. Leave the field empty for the current frame only.
It creates objects for what it finds. Detection runs on every frame you
list, so a wide range takes a while. The job shows its progress and can be
cancelled.

A detection whose class isn't one of this project's classes is skipped. If
a run finds nothing, the class names probably don't match yet: add the
detector's classes in the [Classes](#classes) section first.

## Brush and eraser

Select an object, then pick **Brush / eraser** (<kbd>3</kbd>). A
left-drag paints onto the object's mask and a right-drag erases from it.
The ring under the pointer shows the size. Change it in
[Appearance](#appearance) or with <kbd>Shift</kbd> + mouse wheel.

Each stroke is saved when you release the mouse. A brush-edited mask
counts as manually edited: the **Manually edited only** export option
picks exactly those frames. A later propagation run over the frame does
replace it.

The brush paints only the selected object. With nothing selected it says
so: select an object, or press **Add** next to a class. It doesn't work on
an object deactivated on the frame; press <kbd>D</kbd> to activate it
first.

![Mask corrected with the brush](images/07-brush.png)


## Undo and redo

**Undo** (<kbd>Ctrl</kbd>+<kbd>Z</kbd>) reverts the last brush or eraser
stroke, [merge, split or cut](#merge-split-and-cut), and also brings back
a deleted object, or a class deleted with ✕, with all its masks on every
frame. **Redo** (<kbd>Ctrl</kbd>+<kbd>Y</kbd>) re-applies it.

Brush and eraser strokes can be undone while you stay on the same object
and frame. Deletes, merges, splits and cuts stay undoable while the page
is open, across frame changes; strokes made after them are undone first.
A merge, split or cut can't be undone any more once its objects have been
changed since, for example by a propagation; VISTLabel then says so and
leaves everything as it is. Reloading the page clears the undo history.


## Propagation

Propagation carries masks from the current frame through the rest of the
video with the selected backend (SAM 2.1, SAM 3 or YOLO + SAM).

1. Go to a frame where your objects have good, confirmed masks.
2. In the action bar, type the frame to stop at into **Propagate to:**,
   or click **⇤** for the first frame or **⇥** for the last one. A frame
   before the current one propagates backwards, a frame after it
   forwards. A number outside the video is changed to its first or last
   frame.
3. Click **Run**.

Every object that is active on the current frame is propagated, not only
the selected one. To leave an object out, deactivate it on this frame
(<kbd>D</kbd>). The status shows the progress, and **Cancel** stops the
run. Frames already written are kept.

Propagation replaces the propagated objects' masks on every frame of the
range, including ones you edited with the brush or deactivated.
Only the current frame, the one it starts from, is left as it is. Frames
where the result looks doubtful, such as an object disappearing or reappearing, its area jumping,
or its part count changing, are flagged for [review](#review-queue).

With **Notify** ticked, VISTLabel plays a short sound when a run finishes,
fails or pauses, and shows a browser notification when the tab isn't in
front. Browser notifications need `https` or `localhost`.

![Propagation finished; action bar with the Propagate controls](images/08-propagation.png)

### Propagation runs

**Runs** in the header lists every propagation run of the project,
including ones started in another browser or before a restart. A run can
be paused, resumed or cancelled there. A run interrupted by a restart is
never resumed automatically: it is listed as *interrupted* and continues
from its last saved frame only when you resume it.

![Propagation runs dialog](images/10-tracking-runs.png)

## Axis hints

For a long, thin object, pick **Axis hint**
(<kbd>5</kbd>) and click two or more points along the
object's main axis, then **Save axis hint**. The hint belongs to the
selected object. **Delete axis hint** removes it.

## Review

### Frame review status

Every frame has a review status: **Unreviewed**, **Needs review** (amber)
or **Reviewed** (green). The **Review status** list at the right end of the
action bar shows the current frame's status and saves a new one as soon as
you pick it. <kbd>R</kbd> marks the current frame reviewed. The **Review**
tab does the same and also takes an optional comment.

**Mark all annotated frames reviewed** in the Review tab marks every
annotated frame that isn't reviewed yet. It tells you how many frames that
is, including how many are in the queue, before anything changes.

![Review tab after marking all annotated frames reviewed](images/12-review-tab.png)

### Review queue

The **Queue** tab lists the frames flagged for review, with the reasons
and any review comment. The number on the tab is how many there are.
Click an entry to jump to that frame and select the object. Once it looks
right, click **Solved** to mark the frame reviewed and drop it from the
queue. **Refresh** reloads the list.

![Review queue with flagged frames and the Solved buttons](images/11-review-queue.png)

### Delete frame

**Delete frame** in the action bar leaves the current frame out of every
export and out of the review queue, for example a blurred or duplicated
frame. The video frame and its masks are kept and the frame shows a
*Deleted* badge. **Restore frame** brings it back.

## Splits

The **Splits** tab assigns frame ranges to **train**, **val** or
**excluded**. Ranges are inclusive at both ends. Add as many as you need,
then click **Save splits**.

- With **no ranges at all**, an export puts the last 20% of the exported
  frames, in frame order, into val and the rest into train. A contiguous
  block keeps near-identical neighbouring frames from ending up on both
  sides.
- Once **any range is saved**, only frames inside a train or val range are
  exported. Frames that no range covers are left out, and the export
  report says how many.

The export report also warns when two neighbouring frames land in
different splits.

![Splits tab with a train and a val range](images/13-splits.png)

## Export

**Export** in the header, or on the project card, opens the export dialog.

**Which frames** decides what goes in. The first two options show live
counts.

| Option | Exports |
| --- | --- |
| Reviewed frames only | frames marked Reviewed |
| All annotated frames | every frame with at least one mask, reviewed or not |
| Manually edited only | frames with a brush- or eraser-edited mask |
| Every nth reviewed / annotated | every *n*th of those frames |
| Selected intervals | frames in the ranges you type, e.g. `0-99, 150-200` |
| Every frame that has annotation data | every frame the project ever touched; tick the confirmation |

Deleted frames and deactivated objects are never exported.

The other options:

- **Annotations**: segmentation masks, or bounding boxes (the tight box
  around each mask).
- **Dataset format**: Ultralytics YOLO, or COCO in the layout RF-DETR
  trains from (`train/` and `valid/`, each with an
  `_annotations.coco.json`).
- **Image format**: JPG or PNG.
- **Negative frames**: the fraction of never-annotated frames to add with
  empty labels (1 = all of them), spread evenly through the video. They
  teach the model what *not* to detect.
- **Multi-part masks in YOLO**: a YOLO polygon can't describe a mask with
  separate parts, so choose whether such a mask fails the export, is
  bridged into one outline, or is split into separate instances. COCO
  always keeps the exact shape.
- **Always include exact COCO annotations** adds COCO annotations next to a
  YOLO export.

**Project default** uses the setting from the server configuration. Click
**Start export** and wait for the progress bar. **Previous exports** lists
earlier exports with their settings and a **Download ZIP** link.

![Export dialog](images/14-export-dialog.png)

![Export dialog after a finished export, with Previous exports](images/15-export-done.png)

![Content of an exported dataset.zip (Ultralytics layout with exact COCO annotations)](images/16-exported-files.png)

## System status and theme

When VISTLabel starts, it checks its installation: the workspace folder,
FFmpeg, the Python libraries it needs, the GPU and every model backend
that is enabled. Anything wrong shows up in a box at the top of the
Projects page, for example a missing library, a model whose checkpoint
was not downloaded, or no GPU visible, with what to do about it. An
**Error** means part of VISTLabel can't work at all. A **Warning** means
something is missing or slow. Fix the problem and restart VISTLabel; the
box disappears once nothing is wrong. The same list is in the server's
log.

![Problems found when VISTLabel started](images/19-startup-problems.png)

**System status** on the Projects page shows the environment checks
(storage, FFmpeg, GPU), which model backends are available and why any
aren't, and basic counters. Mention it when you report a problem. The
sun/moon button in the header switches between the dark and light theme,
which your browser remembers.

![System status dialog](images/17-system-status.png)

## Keyboard shortcuts

Letter and number shortcuts don't fire while you type in a text field, and
they leave browser shortcuts such as <kbd>Ctrl</kbd>+<kbd>R</kbd> alone.
The tools are on the number keys <kbd>1</kbd> to <kbd>5</kbd>, on the
number row or the numeric keypad. They go by physical key, so they also
work on a Czech keyboard (<kbd>+</kbd> <kbd>ě</kbd> <kbd>š</kbd>
<kbd>č</kbd> <kbd>ř</kbd>). Tool shortcuts keep working right after you
use a slider or checkbox; only the arrow keys move the slider then.

<!-- shortcuts:begin -->
| Keys | Where | Action |
| --- | --- | --- |
| `Space` | workspace | Play / pause the frames (also while the frame slider or number box has focus) |
| `←` | workspace | Previous frame |
| `→` | workspace | Next frame |
| `Ctrl+Z` | workspace | Undo the last brush stroke, merge, split or cut, or bring back a deleted object or class |
| `Ctrl+Y` | workspace | Redo |
| `1` | workspace | Select tool: click a mask to select it; right click a mask to split, merge or change the class |
| `2` | workspace | Add / remove points (+/-): left click masks the selected object, right click removes an area; Confirm Mask (Enter) saves the mask |
| `3` | workspace | Brush / eraser: left-drag paints the selected object, right-drag erases |
| `4` | workspace | Cut tool: drag a line across a mask to cut it into separate objects |
| `5` | workspace | Axis hint tool |
| `Enter` | workspace | Confirm Mask: save the mask the clicks made; the object stays selected |
| `Esc` | workspace | Refuse Mask: discard the mask the clicks made (not saved yet), else cancel a cut or axis hint, else clear the selection |
| `J` | workspace | Merge the selected objects of one class into one, on every frame |
| `Delete` | workspace | Delete the selected objects (Undo brings them back); a locked object only loses its mask on this frame |
| `D` | workspace | Deactivate / activate the selected object on this frame (leaves it out of the export) |
| `Shift+D` | workspace | Deactivate every object on this frame; when none is active, activate them all again |
| `R` | workspace | Mark the current frame reviewed |
| `Left click` | canvas | With the +/- tool: positive point on the selected object (this belongs to it) |
| `Right click` | canvas | With the +/- tool, while clicking an object: negative point (this does not belong to it) |
| `Right click on a mask` | canvas | Object menu: Split into parts (one object) or Merge (several of one class), then the classes -- picking one moves every selected object to it (with the select or cut tool, or the +/- tool when no object is being clicked) |
| `Shift+Click` | canvas | With the select tool or in the object list: add an object to the selection |
| `Right-drag` | canvas | With the brush / eraser: erase instead of paint |
| `Ctrl+Wheel` | canvas | Zoom around the pointer |
| `Shift+Wheel` | canvas | Change the brush / eraser radius |
| `Enter` | text field | In the new class box: add the class. In a class name box: rename the class. In the description box: find in this frame |
| `Esc` | text field | Cancel a class rename or merge |
| `Esc` | dialogs | Close the open dialog |
<!-- shortcuts:end -->
