/* Copyright (c) 2026 IT4Innovations, VSB-Technical University of Ostrava
 * SPDX-License-Identifier: MIT */
// Class editor for "Create project": how many classes, their names and
// colors. The row order is the exported class number. Plain ES module.

/** Default class colors, in order (the same palette the server falls back to). */
export const CLASS_PALETTE = [
  "#ef4444", "#3b82f6", "#22c55e", "#f59e0b", "#a855f7",
  "#06b6d4", "#ec4899", "#84cc16", "#f97316", "#14b8a6",
];

export function paletteColor(index) {
  return CLASS_PALETTE[index % CLASS_PALETTE.length];
}

/**
 * Wires a count input, a rows container and an "add" button into an editor.
 * Returns `{ collect() -> [{name, color}], reset() }`.
 */
export function setUpClassEditor({ countInput, rowsContainer, addButton, maxClasses = 99 }) {
  const rows = [];

  function renumber() {
    rows.forEach((row, index) => {
      row.number.textContent = String(index);
      row.name.placeholder = `class ${index + 1}`;
      row.name.setAttribute("aria-label", `Name of class ${index}`);
      row.color.setAttribute("aria-label", `Color of class ${index}`);
    });
    countInput.value = String(rows.length);
  }

  function addRow(initial = {}) {
    if (rows.length >= maxClasses) return;
    const index = rows.length;
    const element = document.createElement("div");
    element.className = "lv-class-editor-row";
    const number = document.createElement("span");
    number.className = "lv-class-editor-number";
    const color = document.createElement("input");
    color.type = "color";
    color.className = "lv-class-editor-color";
    color.value = initial.color || paletteColor(index);
    const name = document.createElement("input");
    name.type = "text";
    name.className = "lv-input lv-class-editor-name";
    name.maxLength = 200;
    name.value = initial.name || "";
    name.autocomplete = "off";
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "lv-btn lv-btn-text";
    remove.textContent = "✕";
    remove.title = "Remove this class";
    const row = { element, number, color, name };
    remove.addEventListener("click", () => {
      if (rows.length <= 1) return;
      rows.splice(rows.indexOf(row), 1);
      element.remove();
      renumber();
    });
    element.append(number, color, name, remove);
    rowsContainer.appendChild(element);
    rows.push(row);
    renumber();
  }

  function setCount(count) {
    const wanted = Math.max(1, Math.min(maxClasses, count || 1));
    while (rows.length < wanted) addRow();
    while (rows.length > wanted) rows.pop().element.remove();
    renumber();
  }

  countInput.addEventListener("change", () => setCount(parseInt(countInput.value, 10)));
  addButton.addEventListener("click", () => addRow());

  function reset(count = parseInt(countInput.value, 10) || 2) {
    while (rows.length) rows.pop().element.remove();
    setCount(count);
  }
  reset();

  return {
    reset,
    collect() {
      return rows.map((row, index) => ({
        name: row.name.value.trim() || `class ${index + 1}`,
        color: row.color.value,
      }));
    },
    /** A message when the classes can't be used as they are, else null. */
    validate() {
      const names = this.collect().map((entry) => entry.name);
      const duplicate = names.find((name, index) => names.indexOf(name) !== index);
      return duplicate ? `Two classes are called "${duplicate}"` : null;
    },
  };
}
