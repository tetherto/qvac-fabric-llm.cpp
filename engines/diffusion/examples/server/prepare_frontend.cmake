cmake_minimum_required(VERSION 3.12)

# Keep the modified sources and generated files out of the pinned frontend checkout.
file(REMOVE_RECURSE "${FRONTEND_BUILD_DIR}/src")
file(COPY "${FRONTEND_SOURCE_DIR}/" DESTINATION "${FRONTEND_BUILD_DIR}"
    PATTERN ".git" EXCLUDE
    PATTERN "dist" EXCLUDE
    PATTERN "node_modules" EXCLUDE)

function(replace_frontend_source relative_path before after)
    set(path "${FRONTEND_BUILD_DIR}/${relative_path}")
    file(READ "${path}" source)
    string(REPLACE "\r\n" "\n" source "${source}")
    string(FIND "${source}" "${before}" position)
    if(position EQUAL -1)
        message(FATAL_ERROR "Unexpected bundled frontend contents in ${relative_path}:\n${before}")
    endif()
    string(REPLACE "${before}" "${after}" source "${source}")
    file(WRITE "${path}" "${source}")
endfunction()

# Until the pinned frontend supports Automatic, omit cache options when it is selected.
replace_frontend_source(src/App.vue
    [=[const cacheModes = computed(() => availableCacheModes(generationFeatures.value));]=]
    [=[const cacheModes = computed(() => availableCacheModes(generationFeatures.value, generationMode.value));]=])
replace_frontend_source(src/App.vue
    [=[
const cacheSummary = computed(() => {
    const mode = form.cache.mode || "disabled";
]=]
    [=[
const cacheSummary = computed(() => {
    const mode = form.cache.mode || "disabled";
    if (mode === "auto") {
        return "Automatic";
    }
]=])
replace_frontend_source(src/App.vue
    [=[            const defaults = formFromCapabilities(response);]=]
    [=[
            const currentMode = generationMode.value === "video" ? "vid_gen" : "img_gen";
            const defaults = formFromCapabilities({ ...response, current_mode: currentMode });]=])
replace_frontend_source(src/App.vue
    [=[<option v-for="mode in cacheModes" :key="mode" :value="mode">{{ mode }}</option>]=]
    [=[<option v-for="mode in cacheModes" :key="mode" :value="mode">{{ mode === 'auto' ? 'Automatic' : mode }}</option>]=])
replace_frontend_source(src/App.vue
    [=[v-if="form.cache.mode !== 'disabled'" class="field field--full"><label>Cache Option</label>]=]
    [=[v-if="form.cache.mode !== 'disabled' && form.cache.mode !== 'auto'" class="field field--full"><label>Cache Option</label>]=])

replace_frontend_source(src/lib/form-capabilities.ts
    [=[form.cache.mode = defaults.cache_mode || "disabled";]=]
    [=[form.cache.mode = defaults.cache_mode || (currentMode === "vid_gen" ? "auto" : "disabled");]=])

replace_frontend_source(src/lib/form-request.ts
    [=[
        cache_mode: form.cache.mode || "disabled",
        cache_option: String(form.cache.option || ""),
        scm_mask: String(form.cache.scm_mask || ""),
        scm_policy_dynamic: Boolean(form.cache.scm_policy_dynamic),
]=]
    [=[
        ...(form.cache.mode === "auto" ? {} : {
            cache_mode: form.cache.mode || "disabled",
            cache_option: String(form.cache.option || ""),
            scm_mask: String(form.cache.scm_mask || ""),
            scm_policy_dynamic: Boolean(form.cache.scm_policy_dynamic),
        }),
]=])
replace_frontend_source(src/lib/form-request.ts
    [=[
    if (features.cache) {
        if (!availableCacheModes(features).includes(request.cache_mode)) request.cache_mode = "disabled";
]=]
    [=[
    if (features.cache && request.cache_mode !== undefined) {
        if (!availableCacheModes(features, mode).includes(request.cache_mode)) request.cache_mode = "disabled";
]=])

replace_frontend_source(src/lib/generation-features.ts
    [=[
export function availableCacheModes(features: GenerationFeatures): string[] {
    if (!features.cache) return ["disabled"];
    return ["disabled", ...(features.cache_unet ? ["ucache"] : []),
]=]
    [=[
export function availableCacheModes(features: GenerationFeatures, mode: GenerationMode): string[] {
    const defaults = mode === "video" ? ["auto", "disabled"] : ["disabled"];
    if (!features.cache) return defaults;
    return [...defaults, ...(features.cache_unet ? ["ucache"] : []),
]=])
