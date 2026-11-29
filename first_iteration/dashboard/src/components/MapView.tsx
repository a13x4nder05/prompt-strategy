import { useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import L from "leaflet";
import "leaflet.markercluster";
import { MapPin } from "@phosphor-icons/react";
import type { Lens, Tender } from "../data";
import { LENSES } from "../data";
import { eur, LENS_META, pct, windowLabel } from "../model";
import { useStore } from "../store";
import FilterRail from "./FilterRail";
import TenderDetail from "./TenderDetail";
import { LensCards, useFiltered } from "./ExploreView";

// Hex values of the deal-type colours (Leaflet icons are plain HTML, outside React's CSS variables)
const LENS_HEX: Record<Lens, string> = { open_renewal: "#0f4481", new_field: "#478b8d", new_buyer: "#d0860b", watch: "#8a919c" };
const esc = (s: string) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]!);

type TMarker = L.Marker & { tender?: Tender };

function pinIcon(t: Tender, selected: boolean) {
  const c = LENS_HEX[t.lens[0]];
  const size = selected ? 22 : 14;
  return L.divIcon({
    className: "tf-pin-wrap",
    html: `<span class="tf-pin${selected ? " sel" : ""}" style="--c:${c};width:${size}px;height:${size}px"></span>`,
    iconSize: [size, size],
    iconAnchor: [size / 2, size / 2],
  });
}

/** Cluster icon: a ring split by deal type, with the number of calls in the middle. */
function clusterIcon(cluster: L.MarkerCluster) {
  const ms = cluster.getAllChildMarkers() as TMarker[];
  const n: Record<Lens, number> = { open_renewal: 0, new_field: 0, new_buyer: 0, watch: 0 };
  for (const m of ms) if (m.tender) n[m.tender.lens[0]]++;
  const total = ms.length;
  let acc = 0;
  const stops = LENSES.filter((l) => n[l]).map((l) => {
    const a = (acc / total) * 360;
    acc += n[l];
    return `${LENS_HEX[l]} ${a}deg ${(acc / total) * 360}deg`;
  });
  const size = total < 10 ? 34 : total < 100 ? 42 : total < 1000 ? 50 : 58;
  const label = `${total} calls: ${LENSES.filter((l) => n[l]).map((l) => `${n[l]} ${LENS_META[l].label.toLowerCase()}`).join(", ")}`;
  return L.divIcon({
    className: "tf-cluster-wrap",
    html: `<span class="tf-cluster" style="width:${size}px;height:${size}px;background:conic-gradient(${stops.join(",")})" title="${esc(label)}"><b>${total.toLocaleString("en")}</b></span>`,
    iconSize: [size, size],
  });
}

export default function MapView() {
  const { ds, selected, select } = useStore();
  const { rows, facets, noLens } = useFiltered();
  const box = useRef<HTMLDivElement>(null);
  const map = useRef<L.Map | null>(null);
  const group = useRef<L.MarkerClusterGroup | null>(null);
  const markers = useRef<Map<number, TMarker>>(new Map());
  const lastSel = useRef<number | null>(null);
  const [counts, setCounts] = useState({ shown: 0, coarse: 0 });

  // map and cluster layer, once
  useEffect(() => {
    if (!box.current || map.current) return;
    const m = L.map(box.current, { zoomControl: true, worldCopyJump: true, preferCanvas: false }).setView([52, 13], 4);
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 18,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors · regions &copy; EuroGeographics (GISCO)',
    }).addTo(m);
    const g = L.markerClusterGroup({
      chunkedLoading: true,
      showCoverageOnHover: false,
      spiderfyOnMaxZoom: true,
      maxClusterRadius: (z) => (z < 6 ? 60 : z < 9 ? 45 : 30),
      iconCreateFunction: clusterIcon,
    });
    m.addLayer(g);
    map.current = m;
    group.current = g;
    return () => {
      m.remove();
      map.current = null;
      group.current = null;
    };
  }, []);

  // pins for the filtered calls
  useEffect(() => {
    const g = group.current;
    const m = map.current;
    if (!g || !m) return;
    g.clearLayers();
    markers.current = new Map();
    const list: TMarker[] = [];
    let coarse = 0;
    for (const t of rows) {
      if (t.lat == null || t.lon == null) continue;
      if (t.geoP !== 3) coarse++;
      const mk = L.marker([t.lat, t.lon], { icon: pinIcon(t, t.i === selected), title: `${t.bn}: ${LENS_META[t.lens[0]].label}`, keyboard: true }) as TMarker;
      mk.tender = t;
      mk.bindPopup(() => popup(t, ds.groupLabel.get(t.g) ?? "", () => select(t.i), map.current), { maxWidth: 320, minWidth: 260 });
      markers.current.set(t.i, mk);
      list.push(mk);
    }
    g.addLayers(list);
    setCounts({ shown: list.length, coarse });
    if (list.length) {
      // fit to mainland Europe when most pins are there (overseas regions such as Réunion would zoom out to the world)
      const ll = list.map((x) => x.getLatLng());
      const eu = ll.filter((p) => p.lat > 34 && p.lat < 72 && p.lng > -25 && p.lng < 45);
      const b = L.latLngBounds(eu.length >= ll.length * 0.9 ? eu : ll);
      m.fitBounds(b.pad(0.08), { maxZoom: 9, animate: false });
    }
    lastSel.current = null;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [rows, ds]);

  // highlight the open call
  useEffect(() => {
    const prev = lastSel.current != null ? markers.current.get(lastSel.current) : null;
    if (prev?.tender) prev.setIcon(pinIcon(prev.tender, false));
    const cur = selected != null ? markers.current.get(selected) : null;
    if (cur?.tender) {
      cur.setIcon(pinIcon(cur.tender, true));
      cur.setZIndexOffset(1000);
    }
    lastSel.current = selected;
  }, [selected, rows]);

  useEffect(() => {
    const t = setTimeout(() => map.current?.invalidateSize(), 250);
    return () => clearTimeout(t);
  }, [selected]);

  const byLens = useMemo(() => {
    const n: Record<Lens, number> = { open_renewal: 0, new_field: 0, new_buyer: 0, watch: 0 };
    for (const t of rows) for (const l of t.lens) n[l]++;
    return n;
  }, [rows]);

  return (
    <div className={`explore${selected != null ? " has-detail" : ""}`}>
      <FilterRail facets={facets} total={rows.length} />
      <div className="content map-content">
        <LensCards counts={facets.lens} rows={noLens} />
        <section className="panel map-panel" aria-label="Map of predicted calls">
          <div className="panel-head">
            <MapPin size={18} aria-hidden style={{ color: "var(--primary)" }} />
            <h2>Where the {counts.shown.toLocaleString("en")} calls are</h2>
            <span className="helper" style={{ margin: 0 }}>
              Click a pin for the call, a ring to zoom in. Colours show the deal types inside each ring.
            </span>
          </div>
          <div className="map-box" ref={box} />
          <div className="map-legend" aria-label="Legend">
            {LENSES.map((l) => (
              <span key={l} style={{ "--c": LENS_META[l].color } as CSSProperties}>
                <i />
                {LENS_META[l].label} <b className="num">{byLens[l].toLocaleString("en")}</b>
              </span>
            ))}
            <span className="helper" style={{ margin: 0 }}>
              Pins sit at the centre of the buyer's NUTS 3 region (from its TED notices), not at its street address
              {counts.coarse ? `; ${counts.coarse.toLocaleString("en")} buyers without one sit at their country's centre` : ""}.
            </span>
          </div>
        </section>
      </div>
      {selected != null && ds.tenders[selected] && <TenderDetail t={ds.tenders[selected]} key={selected} />}
    </div>
  );
}

function popup(t: Tender, groupLabel: string, open: () => void, map?: L.Map | null): HTMLElement {
  const el = document.createElement("div");
  el.className = "tf-popup";
  const lens = LENS_META[t.lens[0]];
  el.innerHTML = `
    <div class="tf-pop-badge" style="--c:${LENS_HEX[t.lens[0]]}">${esc(t.lens[0] === "new_buyer" && t.pre ? "Pre-medtech" : lens.label)}</div>
    <div class="tf-pop-title">${esc(t.bn)}</div>
    <div class="tf-pop-sub">${esc(t.region ?? t.c)} · ${esc(t.g === "any" ? "" : t.g)} ${esc(groupLabel)}</div>
    <dl>
      <dt>Chance of a call</dt><dd>${pct(t.p12)}</dd>
      <dt>Expected</dt><dd>${esc(windowLabel(t))}</dd>
      <dt>Incumbent keeps</dt><dd>${t.keep == null ? "no incumbent" : pct(t.keep)}</dd>
      <dt>Est. value</dt><dd>${eur(t.v)}</dd>
    </dl>`;
  const b = document.createElement("button");
  b.className = "btn primary";
  b.textContent = "Open details";
  b.onclick = () => {
    open();
    map?.closePopup();
  };
  el.appendChild(b);
  return el;
}
