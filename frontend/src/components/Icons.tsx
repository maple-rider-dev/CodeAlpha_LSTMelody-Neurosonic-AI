import type { SVGProps } from "react";

const base = (props: SVGProps<SVGSVGElement>) => ({
  viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", strokeWidth: 1.8,
  strokeLinecap: "round" as const, strokeLinejoin: "round" as const, "aria-hidden": true, ...props,
});

type P = SVGProps<SVGSVGElement>;
export const IconDashboard = (p: P) => (<svg {...base(p)}><rect x="3" y="3" width="7" height="9" rx="1.5" /><rect x="14" y="3" width="7" height="5" rx="1.5" /><rect x="14" y="12" width="7" height="9" rx="1.5" /><rect x="3" y="16" width="7" height="5" rx="1.5" /></svg>);
export const IconStudio = (p: P) => (<svg {...base(p)}><path d="M3 12h2l2-6 3 12 3-9 2 5 2-2h4" /></svg>);
export const IconHistory = (p: P) => (<svg {...base(p)}><path d="M3 12a9 9 0 1 0 3-6.7L3 8" /><path d="M3 3v5h5" /><path d="M12 7v5l3 2" /></svg>);
export const IconTraining = (p: P) => (<svg {...base(p)}><path d="M3 3v18h18" /><path d="M7 15l4-5 3 3 5-7" /></svg>);
export const IconModels = (p: P) => (<svg {...base(p)}><path d="M12 2l9 5v10l-9 5-9-5V7z" /><path d="M3 7l9 5 9-5M12 12v10" /></svg>);
export const IconPlay = (p: P) => (<svg {...base(p)}><path d="M7 4.5v15l12-7.5z" fill="currentColor" stroke="none" /></svg>);
export const IconPause = (p: P) => (<svg {...base(p)}><rect x="6" y="4.5" width="4" height="15" rx="1" fill="currentColor" stroke="none" /><rect x="14" y="4.5" width="4" height="15" rx="1" fill="currentColor" stroke="none" /></svg>);
export const IconStop = (p: P) => (<svg {...base(p)}><rect x="6" y="6" width="12" height="12" rx="1.5" fill="currentColor" stroke="none" /></svg>);
export const IconDownload = (p: P) => (<svg {...base(p)}><path d="M12 3v12m0 0l-4-4m4 4l4-4" /><path d="M4 17v3h16v-3" /></svg>);
export const IconTrash = (p: P) => (<svg {...base(p)}><path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13" /></svg>);
export const IconUpload = (p: P) => (<svg {...base(p)}><path d="M12 21V9m0 0l-4 4m4-4l4 4" /><path d="M4 7V4h16v3" /></svg>);
export const IconRefresh = (p: P) => (<svg {...base(p)}><path d="M20 11a8 8 0 0 0-14.9-3.5L4 9" /><path d="M4 4v5h5" /><path d="M4 13a8 8 0 0 0 14.9 3.5L20 15" /><path d="M20 20v-5h-5" /></svg>);
export const IconCheck = (p: P) => (<svg {...base(p)}><path d="M5 12.5l4.5 4.5L19 7" /></svg>);
export const IconAlert = (p: P) => (<svg {...base(p)}><path d="M12 3l9.5 17h-19z" /><path d="M12 10v4M12 17.5v.01" /></svg>);
export const IconX = (p: P) => (<svg {...base(p)}><path d="M6 6l12 12M18 6L6 18" /></svg>);
export const IconSpark = (p: P) => (<svg {...base(p)}><path d="M12 3v4M12 17v4M3 12h4M17 12h4M6 6l2.5 2.5M15.5 15.5L18 18M6 18l2.5-2.5M15.5 8.5L18 6" /></svg>);
export const IconWave = (p: P) => (<svg {...base(p)}><path d="M4 10v4M8 6v12M12 3v18M16 7v10M20 10v4" /></svg>);
export const IconLoader = (p: P) => (<svg {...base(p)} className="spin"><path d="M12 3a9 9 0 1 0 9 9" /></svg>);
