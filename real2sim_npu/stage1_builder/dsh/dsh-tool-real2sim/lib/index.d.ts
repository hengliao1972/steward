/** World Harness tools for AR2S video-to-MuJoCo scene building & SysID. */
import type { Context } from "@deepseek-ai/cordis";
import { type ToolDefinition } from "@deepseek-ai/dsh-tools";
export declare const name = "steward-tool-real2sim";
export declare const inject: string[];
export interface Config {
    endpoint?: string;
    timeoutMs?: number;
}
export declare function real2simTools(config?: Config): ToolDefinition[];
export declare function apply(ctx: Context, config?: Config): void;
