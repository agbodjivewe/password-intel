const fmt = (v) => (Number.isInteger(v) ? v : v.toFixed(2));

export default function FeatureGrid({ features, labels, groups }) {
  return (
    <div className="fgrid">
      {Object.entries(groups).map(([group, keys]) => (
        <div className="fgroup" key={group}>
          <h4>{group}</h4>
          {keys.map((k) => (
            <div className="frow" key={k}>
              <span>{labels[k] ?? k}</span>
              <b>{fmt(features[k])}</b>
            </div>
          ))}
        </div>
      ))}
    </div>
  );
}
