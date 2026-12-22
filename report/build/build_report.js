// Builds the Assignment 4 report .docx in the style of the Assignment 3 report.
// Usage: node build_report.js <content.js> <repo_dir> <out.docx>
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell,
  WidthType, ShadingType, BorderStyle, ImageRun, PageBreak, TableOfContents, LevelFormat,
  Footer, PageNumber, ExternalHyperlink,
} = require("docx");

const [contentFile, repo, outFile] = process.argv.slice(2);
const content = require(path.resolve(contentFile));
const FONT = "Arial";
const PAGE_W = 11906, MARGIN = 1440, TEXT_W = PAGE_W - 2 * MARGIN; // A4, 1 inch margins
let tableNo = 0, figureNo = 0;

// Unicode super- and subscript digits become real super/subscript runs: Arial lacks those glyphs.
const SUP = { "⁻": "−", "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9" };
const SUB = { "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4", "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9" };
function plain(text, opts) {
  const out = [];
  const re = /([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)|([₀₁₂₃₄₅₆₇₈₉]+)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ ...opts, text: text.slice(last, m.index) }));
    if (m[1]) out.push(new TextRun({ ...opts, text: [...m[1]].map((c) => SUP[c]).join(""), superScript: true }));
    else out.push(new TextRun({ ...opts, text: [...m[2]].map((c) => SUB[c]).join(""), subScript: true }));
    last = re.lastIndex;
  }
  if (last < text.length) out.push(new TextRun({ ...opts, text: text.slice(last) }));
  return out;
}

// **bold**, *italic* and [text](url) inside one string.
function runs(text, base = {}) {
  const out = [];
  const re = /\*\*(.+?)\*\*|\*(.+?)\*|\[(.+?)\]\((https?:\/\/[^)]+)\)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(...plain(text.slice(last, m.index), { font: FONT, ...base }));
    if (m[1]) out.push(...plain(m[1], { bold: true, font: FONT, ...base }));
    else if (m[2]) out.push(...plain(m[2], { italics: true, font: FONT, ...base }));
    else out.push(new ExternalHyperlink({ link: m[4], children: [new TextRun({ text: m[3], style: "Hyperlink", font: FONT, ...base })] }));
    last = re.lastIndex;
  }
  if (last < text.length) out.push(...plain(text.slice(last), { font: FONT, ...base }));
  return out;
}

const para = (text, opts = {}) => new Paragraph({ children: runs(text, opts.run), spacing: { after: 120, line: 276 }, ...opts.paragraph });
const center = (text, size, bold = false, after = 120) =>
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after }, children: [new TextRun({ text, size, bold, font: FONT })] });

const border = { style: BorderStyle.SINGLE, size: 4, color: "999999" };
const borders = { top: border, bottom: border, left: border, right: border };

function table(spec) {
  tableNo += 1;
  const widths = spec.widths || spec.header.map(() => 1);
  const total = widths.reduce((a, b) => a + b, 0);
  const cols = widths.map((w) => Math.floor((w / total) * TEXT_W));
  cols[cols.length - 1] += TEXT_W - cols.reduce((a, b) => a + b, 0);
  const cell = (text, i, head) => new TableCell({
    borders, width: { size: cols[i], type: WidthType.DXA },
    shading: head ? { fill: "E8EEF7", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({ alignment: spec.leftFirst && i === 0 && !head ? AlignmentType.LEFT : AlignmentType.CENTER,
      children: runs(String(text), { size: 19, bold: head || undefined }) })],
  });
  return [
    new Paragraph({ keepNext: true, spacing: { before: 200, after: 80 },
      children: [new TextRun({ text: `Table ${tableNo}: `, bold: true, font: FONT }), ...runs(spec.caption)] }),
    new Table({
      width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: cols,
      rows: [new TableRow({ tableHeader: true, children: spec.header.map((h, i) => cell(h, i, true)) }),
        ...spec.rows.map((r) => new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, i, false)) }))],
    }),
    new Paragraph({ spacing: { after: 120 }, children: [] }),
  ];
}

function figure(spec) {
  figureNo += 1;
  const file = path.join(repo, spec.path);
  const buf = fs.readFileSync(file);
  // PNG header: width and height at byte 16 and 20.
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const widthPx = (spec.width || 6.2) * 96;
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 160, after: 60 },
      children: [new ImageRun({ type: "png", data: buf, transformation: { width: widthPx, height: widthPx * h / w },
        altText: { title: spec.caption, description: spec.caption, name: path.basename(file) } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
      children: [new TextRun({ text: `Figure ${figureNo}: `, bold: true, font: FONT, size: 20 }), ...runs(spec.caption, { size: 20 })] }),
  ];
}

// A shaded box that marks a part another team member writes; not counted as a table.
function todo(spec) {
  const fill = { fill: "FFF4CE", type: ShadingType.CLEAR, color: "auto" };
  const edge = { style: BorderStyle.SINGLE, size: 6, color: "E0B400" };
  const lines = [
    new Paragraph({ spacing: { after: 80 }, children: [new TextRun({ text: `To be written by ${spec.who}`, bold: true, font: FONT, color: "7A5C00" })] }),
    ...(spec.text ? [new Paragraph({ spacing: { after: 80 }, children: runs(spec.text, { size: 20 }) })] : []),
    ...(spec.items || []).map((t) => new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 40 }, children: runs(t, { size: 20 }) })),
  ];
  return [
    new Table({ width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: [TEXT_W],
      rows: [new TableRow({ children: [new TableCell({ width: { size: TEXT_W, type: WidthType.DXA }, shading: fill,
        borders: { top: edge, bottom: edge, left: edge, right: edge }, margins: { top: 120, bottom: 120, left: 160, right: 160 },
        children: lines })] })] }),
    new Paragraph({ spacing: { after: 120 }, children: [] }),
  ];
}

function block(b) {
  if (b.todo) return todo(b.todo);
  if (b.h1) return [new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: !!b.newPage, children: [new TextRun({ text: b.h1, font: FONT })] })];
  if (b.h2) return [new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: b.h2, font: FONT })] })];
  if (b.h3) return [new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun({ text: b.h3, font: FONT })] })];
  if (b.p) return [para(b.p)];
  if (b.q) return [para(b.q, { run: { italics: true } })];
  if (b.bullets) return b.bullets.map((t) => new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 60, line: 276 }, children: runs(t) }));
  if (b.numbered) return b.numbered.map((t) => new Paragraph({ numbering: { reference: b.ref || "numbers", level: 0 }, spacing: { after: 60, line: 276 }, children: runs(t) }));
  if (b.table) return table(b.table);
  if (b.figure) return figure(b.figure);
  if (b.pagebreak) return [new Paragraph({ children: [new PageBreak()] })];
  throw new Error("Unknown block " + JSON.stringify(b).slice(0, 80));
}

// Cairo University (left) and Faculty of Engineering (right) logos at the top of the cover.
function logos() {
  const files = ["gamm3a1.png", "gamm3a2.png"].map((f) => path.join(__dirname, f));
  if (!files.every((f) => fs.existsSync(f))) return [new Paragraph({ spacing: { before: 1200 }, children: [] })];
  const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
  const noBorders = { top: none, bottom: none, left: none, right: none, insideHorizontal: none, insideVertical: none };
  const H = 120; // logo height in pixels (1.25 inch)
  const img = (file) => {
    const buf = fs.readFileSync(file);
    const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
    return new ImageRun({ type: "png", data: buf, transformation: { width: Math.round(H * w / h), height: H },
      altText: { title: path.basename(file), description: "Logo", name: path.basename(file) } });
  };
  const half = Math.floor(TEXT_W / 2);
  const cell = (file, align) => new TableCell({ borders: noBorders, width: { size: half, type: WidthType.DXA },
    children: [new Paragraph({ alignment: align, children: [img(file)] })] });
  return [
    new Paragraph({ spacing: { before: 400 }, children: [] }),
    new Table({ width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: [half, TEXT_W - half], borders: noBorders,
      rows: [new TableRow({ children: [cell(files[0], AlignmentType.LEFT), cell(files[1], AlignmentType.RIGHT)] })] }),
    new Paragraph({ spacing: { before: 240 }, children: [] }),
  ];
}

function cover(c) {
  const studentCols = [Math.floor(TEXT_W * 0.62), TEXT_W - Math.floor(TEXT_W * 0.62)];
  const sc = (t, i, head) => new TableCell({ borders, width: { size: studentCols[i], type: WidthType.DXA },
    margins: { top: 80, bottom: 80, left: 120, right: 120 },
    shading: head ? { fill: "E8EEF7", type: ShadingType.CLEAR, color: "auto" } : undefined,
    children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: t, bold: head, font: FONT })] })] });
  return [
    ...logos(),
    center("Cairo University", 32, true), center("Faculty of Engineering", 28, true),
    center("Computer Engineering Department", 24, false, 360),
    center("CMPS458: Reinforcement Learning", 28, true), center("Fall 2026", 24, false, 480),
    center(c.assignment, 36, true, 200), center(c.title, 30, true, 80), center(c.subtitle, 26, true, 600),
    center(c.submittedTo, 24, false, 360),
    new Table({ width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: studentCols, alignment: AlignmentType.CENTER,
      rows: [new TableRow({ children: [sc("Student Name", 0, true), sc("Student Code", 1, true)] }),
        ...c.students.map(([n, code]) => new TableRow({ children: [sc(n, 0), sc(code, 1)] }))] }),
    new Paragraph({ spacing: { before: 600 }, alignment: AlignmentType.CENTER, children: [new TextRun({ text: c.date, size: 24, font: FONT })] }),
    new Paragraph({ children: [new PageBreak()] }),
    new Paragraph({ spacing: { after: 200 }, children: [new TextRun({ text: "Table of Contents", bold: true, size: 32, font: FONT })] }),
    new TableOfContents("Table of Contents", { hyperlink: true, headingStyleRange: "1-2" }),
    new Paragraph({ children: [new PageBreak()] }),
  ];
}

const heading = (size, italics = false) => ({
  run: { font: FONT, size, bold: true, italics, color: "000000" },
  paragraph: { spacing: { before: size >= 30 ? 360 : 240, after: 120 }, keepNext: true, keepLines: true },
});

const doc = new Document({
  creator: "CMPS458 team", title: content.cover.title, features: { updateFields: true },
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, ...heading(32), paragraph: { ...heading(32).paragraph, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, ...heading(26), paragraph: { ...heading(26).paragraph, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true, ...heading(23, true), paragraph: { ...heading(23, true).paragraph, outlineLevel: 2 } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
    ...["numbers", "numbers2", "numbers3"].map((reference) => ({ reference, levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] })),
  ] },
  sections: [{
    properties: { page: { size: { width: PAGE_W, height: 16838 }, margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 18, color: "666666" })] })] }) },
    children: [...cover(content.cover), ...content.blocks.flatMap(block)],
  }],
});

Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(outFile, buf); console.log(`wrote ${outFile}: ${tableNo} tables, ${figureNo} figures`); });
