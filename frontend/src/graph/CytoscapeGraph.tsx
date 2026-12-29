import cytoscape, { type ElementDefinition, type StylesheetJson } from "cytoscape";
import { useEffect, useRef } from "react";

const COLOURS = {
  supporting: "#2f8a57",
  contradicting: "#c0392b",
  mixed: "#c98a12",
  noEffect: "#8c8c84",
  structure: "#b5b5ad",
  finding: "#23577a",
  concept: "#e5eef4",
  conceptBorder: "#23577a",
  paper: "#ffffff",
  paperBorder: "#5f5f58",
  text: "#1d1d1b",
};

const STYLE: StylesheetJson = [
  {
    selector: "node",
    style: {
      label: "data(label)",
      "font-size": 10,
      color: COLOURS.text,
      "text-wrap": "wrap",
      "text-max-width": "140px",
      "text-valign": "bottom",
      "text-margin-y": 4,
      "border-width": 1.5,
    },
  },
  {
    selector: "node.finding",
    style: {
      shape: "round-rectangle",
      width: 34,
      height: 22,
      "background-color": COLOURS.finding,
      "border-color": COLOURS.finding,
      "font-weight": "bold",
    },
  },
  {
    selector: "node.concept",
    style: {
      shape: "ellipse",
      width: 26,
      height: 26,
      "background-color": COLOURS.concept,
      "border-color": COLOURS.conceptBorder,
    },
  },
  {
    selector: "node.paper",
    style: {
      shape: "diamond",
      width: 18,
      height: 18,
      "font-size": 8,
      "background-color": COLOURS.paper,
      "border-color": COLOURS.paperBorder,
    },
  },
  {
    selector: "node:selected",
    style: { "border-width": 4, "border-color": "#173c55" },
  },
  {
    selector: "edge",
    style: {
      width: 2,
      "curve-style": "bezier",
      "target-arrow-shape": "triangle",
      "arrow-scale": 0.8,
      "line-color": COLOURS.structure,
      "target-arrow-color": COLOURS.structure,
    },
  },
  {
    selector: "edge.supporting",
    style: { "line-color": COLOURS.supporting, "target-arrow-color": COLOURS.supporting },
  },
  {
    selector: "edge.contradicting",
    style: { "line-color": COLOURS.contradicting, "target-arrow-color": COLOURS.contradicting },
  },
  {
    selector: "edge.mixed",
    style: { "line-color": COLOURS.mixed, "target-arrow-color": COLOURS.mixed },
  },
  {
    selector: "edge.no-effect",
    style: { "line-color": COLOURS.noEffect, "target-arrow-color": COLOURS.noEffect },
  },
  {
    selector: "edge.link",
    style: { "line-style": "dashed", "target-arrow-shape": "none", width: 1.5 },
  },
];

interface Props {
  elements: ElementDefinition[];
  onSelect(id: string | null): void;
}

export function CytoscapeGraph({ elements, onSelect }: Props) {
  const container = useRef<HTMLDivElement>(null);
  const select = useRef(onSelect);

  useEffect(() => {
    select.current = onSelect;
  }, [onSelect]);

  useEffect(() => {
    if (!container.current) return;
    const cy = cytoscape({
      container: container.current,
      elements,
      style: STYLE,
      layout: { name: "cose", animate: false, padding: 30, nodeRepulsion: () => 9000 },
      minZoom: 0.2,
      maxZoom: 3,
      wheelSensitivity: 0.3,
    });
    cy.on("tap", "node", (event) => select.current(event.target.id()));
    cy.on("tap", (event) => {
      if (event.target === cy) select.current(null);
    });
    return () => cy.destroy();
  }, [elements]);

  return <div ref={container} style={{ width: "100%", height: "100%" }} />;
}
