import {proxy,validId,sameOrigin} from "@/lib/api/server";
export async function POST(request:Request,{params}:{params:Promise<{buildId:string}>}){
 if(!sameOrigin(request))return Response.json({detail:"禁止跨站提交"},{status:403});
 const {buildId}=await params;if(!validId(buildId))return Response.json({detail:"无效任务编号"},{status:400});return proxy(`/${buildId}/resume`,"POST");
}
