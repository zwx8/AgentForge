import {proxy,validId} from "@/lib/api/server";
export async function GET(request:Request,{params}:{params:Promise<{buildId:string}>}){
 void request;
 const {buildId}=await params;if(!validId(buildId))return Response.json({detail:"无效任务编号"},{status:400});return proxy(`/${buildId}/download`,"GET");
}
