export async function requestUrl(): Promise<never> {
	throw new Error("Mock requestUrl called in unit test");
}
