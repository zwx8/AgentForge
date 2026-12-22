import {Suspense} from "react";
import {BuildStatus} from "@/features/builds/build-status";
async function Detail({params}:{params:Promise<{buildId:string}>}){const {buildId}=await params;return <BuildStatus id={buildId}/>}
export default function Page({params}:{params:Promise<{buildId:string}>}){return <Suspense fallback={<p className="af-content">加载任务…</p>}><Detail params={params}/></Suspense>}
