import { lazy, Suspense } from "react";
import { HashRouter, Route, Routes } from "react-router-dom";
import { PageShell } from "./components/layout/PageShell";
import { LoadingState } from "./components/ui/LoadingState";
import { MISSION02_NAV } from "./theme/tokens";

// Keep landing route lightweight and lazy-load every mission page on demand.
const HomePage = lazy(() =>
  import("./pages/HomePage").then((m) => ({ default: m.HomePage })),
);
const BigPicturePage = lazy(() =>
  import("./pages/BigPicturePage").then((m) => ({ default: m.BigPicturePage })),
);
const MissingPage = lazy(() =>
  import("./pages/MissingPage").then((m) => ({ default: m.MissingPage })),
);
const BiodiversityPage = lazy(() =>
  import("./pages/BiodiversityPage").then((m) => ({ default: m.BiodiversityPage })),
);
const InvestigatePage = lazy(() =>
  import("./pages/InvestigatePage").then((m) => ({ default: m.InvestigatePage })),
);
const PlaceholderPage = lazy(() =>
  import("./pages/PlaceholderPage").then((m) => ({ default: m.PlaceholderPage })),
);
const Mission02OverviewPage = lazy(() =>
  import("./pages/Mission02OverviewPage").then((m) => ({ default: m.Mission02OverviewPage })),
);
const FalsificationPage = lazy(() =>
  import("./pages/FalsificationPage").then((m) => ({ default: m.FalsificationPage })),
);
const Mission02Page = lazy(() =>
  import("./pages/Mission02Page").then((m) => ({ default: m.Mission02Page })),
);
const EvidenceLabPage = lazy(() =>
  import("./pages/EvidenceLabPage").then((m) => ({ default: m.EvidenceLabPage })),
);
const BirdAudioPage = lazy(() =>
  import("./pages/BirdAudioPage").then((m) => ({ default: m.BirdAudioPage })),
);
const WildlifePhotoPage = lazy(() =>
  import("./pages/WildlifePhotoPage").then((m) => ({ default: m.WildlifePhotoPage })),
);

function RouteFallback() {
  return (
    <div className="mx-auto max-w-7xl px-5 py-16 sm:px-8">
      <LoadingState message="Loading view…" />
    </div>
  );
}

export default function App() {
  return (
    <HashRouter>
      <PageShell>
        <Suspense fallback={<RouteFallback />}>
          <Routes>
            <Route path="/audio" element={<BirdAudioPage />} />
            <Route path="/photo" element={<WildlifePhotoPage />} />
            <Route path="/lab" element={<EvidenceLabPage />} />
            <Route path="/mission02" element={<Mission02OverviewPage />} />
            <Route path="/mission02/falsification" element={<FalsificationPage />} />
            {MISSION02_NAV.filter((item) => item.path !== "/mission02" && item.path !== "/mission02/falsification" && item.path !== "/lab").map((item) => (
              <Route key={item.path} path={item.path} element={<Mission02Page path={item.path} />} />
            ))}
            <Route path="/" element={<HomePage />} />
            <Route path="/big-picture" element={<BigPicturePage />} />
            <Route path="/missing" element={<MissingPage />} />
            <Route path="/biodiversity" element={<BiodiversityPage />} />
            <Route path="/investigate" element={<InvestigatePage />} />
            <Route
              path="/evidence"
              element={
                <PlaceholderPage
                  eyebrow="Section F · Methods & Audit Trail"
                  title="Scientific Evidence"
                  purpose="Offer judges and reviewers transparent access to validation metrics, audit disclosures, claim boundaries, glossary definitions, and dataset SHA-256 provenance."
                  plannedFeatures={[
                    "Nested validation metrics and calibration trail",
                    "Full Stage 9, 9.1, 10 & 11 disclosures",
                    "Demonstrated vs model-dependent claim matrix",
                    "Plain-language glossary and file checksum list",
                  ]}
                  scientificNote="This page will preserve every scientific limitation and never expose hidden ground-truth labels."
                />
              }
            />
            <Route path="*" element={<HomePage />} />
          </Routes>
        </Suspense>
      </PageShell>
    </HashRouter>
  );
}
