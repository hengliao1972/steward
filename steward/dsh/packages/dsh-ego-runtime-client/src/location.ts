/** Validate an RGB-D localization before exposing its measurements to the model. */
import { EgoError, type JsonObject } from '@steward/dsh-ego'
import { object } from './sensor-packet.ts'

function vector(value: unknown, size: number): value is number[] {
  return Array.isArray(value) && value.length === size && value.every(Number.isFinite)
}

function checkMask(counts: unknown, area: number, pixels: number, profile: 'off' | 'toy'): void {
  if (!Array.isArray(counts)) {
    const summary = object(counts)
    const { elementCount: runs, shape } = summary
    const limit = profile === 'toy' ? 64 : 2048
    if (Object.keys(summary).length !== 3 || summary.rawSamplesOmitted !== true
      || typeof runs !== 'number' || !Number.isSafeInteger(runs) || runs <= limit
      || !vector(shape, 1) || shape[0] !== runs || pixels < Math.floor(runs / 2)
      || area - pixels < Math.ceil(runs / 2) - 1) {
      throw new EgoError('Invalid localization mask omission summary')
    }
    return
  }
  let total = 0, foreground = 0
  for (const [index, count] of counts.entries()) {
    if (!Number.isSafeInteger(count) || count < 0) throw new EgoError('Invalid localization mask run length')
    total += count
    if (index % 2 === 1) foreground += count
  }
  if (total !== area || foreground !== pixels) throw new EgoError('Localization mask does not match the reported pixel count')
}

/**
 * Check the selected view, review outcome and row-major mask against the measured pixels.
 * @param value - response from the robot's localization endpoint.
 * @param target - requested object phrase.
 * @param camera - explicitly requested camera, if supplied.
 * @param profile - selects the runtime's public mask length limit.
 * @returns consistent localization evidence or an explicit abstention.
 */
export function parseLocation(value: unknown, target: string, camera: string | undefined, profile: 'off' | 'toy'): JsonObject {
  const packet = object(value)
  const { status, found, point_xy: point, bbox_xyxy: box, position_camera_m: xyz, position_odom_m: odom } = packet
  if (packet.ok !== true || packet.target !== target || typeof packet.camera !== 'string' || !packet.camera
    || (camera !== undefined && packet.camera !== camera)
    || (status !== 'confirmed' && status !== 'mixed' && status !== 'relative' && status !== 'abstain')
    || found !== (status !== 'abstain')) {
    throw new EgoError('Invalid localization response for the requested target or camera')
  }
  const { size_hw: size, counts } = object(packet.mask)
  if (!vector(size, 2) || !size.every(n => Number.isSafeInteger(n) && n > 0)) {
    throw new EgoError('Invalid localization mask dimensions')
  }
  const [height, width] = size
  const area = height * width, pixels = packet.pixel_count
  if (!Number.isSafeInteger(area) || typeof pixels !== 'number' || !Number.isSafeInteger(pixels)
    || pixels < 0 || pixels > area || found !== (pixels > 0)) {
    throw new EgoError('Invalid localization pixel count')
  }
  checkMask(counts, area, pixels, profile)
  if (found) {
    if (!vector(point, 2) || point[0] < 0 || point[0] >= width || point[1] < 0 || point[1] >= height
      || !vector(box, 4) || box[0] < 0 || box[0] > box[2] || box[2] > width
      || box[1] < 0 || box[1] > box[3] || box[3] > height
      || (xyz !== null && !vector(xyz, 3)) || (odom != null && !vector(odom, 3))) {
      throw new EgoError('Invalid localization coordinates')
    }
  } else if (point !== null || box !== null || xyz !== null || odom != null) {
    throw new EgoError('Abstained localization includes unexpected coordinates')
  }
  return packet
}
