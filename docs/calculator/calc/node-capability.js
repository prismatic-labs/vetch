/** True when Node built-ins are available (not Edge / browser). */
export function canUseNodeCalibration() {
    const getBuiltinModule = globalThis.process?.getBuiltinModule;
    return typeof getBuiltinModule === "function";
}
