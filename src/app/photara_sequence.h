/* SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <fstream>
#include <map>
#include <numeric>

#include "scene/mesh.h"
#include "scene/object.h"
#include "util/transform.h"

CCL_NAMESPACE_BEGIN

/* Manifest text format: frame number, camera matrix, object count, and pairs
 * of quoted XML object names and matrices. Matrices use three row-major rows. */
inline bool read_sequence_transform(std::istream &input, Transform &transform)
{
  return bool(input >> transform.x.x >> transform.x.y >> transform.x.z >> transform.x.w >>
              transform.y.x >> transform.y.y >> transform.y.z >> transform.y.w >>
              transform.z.x >> transform.z.y >> transform.z.z >> transform.z.w);
}

/* Little-endian cache: uint32 mesh count, then for each expanded triangle mesh
 * a uint32 name length, UTF-8 name, uint32 vertex count, uint32 flags
 * (bit 0: has UVs, bit 1: topology changed), float3 positions and normals,
 * and optional float2 UVs. Each consecutive group of three vertices is a triangle. */
inline bool update_sequence_meshes(const string &path,
                                   const std::map<string, Object *> &objects,
                                   const bool motion,
                                   const bool consecutive,
                                   Scene *scene)
{
  std::ifstream input(path, std::ios::binary);
  const auto read = [&](void *data, const size_t bytes) {
    return bool(input.read(static_cast<char *>(data), bytes));
  };
  uint32_t meshes;
  if (!read(&meshes, sizeof(meshes)) || meshes > objects.size()) {
    return false;
  }
  for (uint32_t i = 0; i < meshes; ++i) {
    uint32_t name_size;
    uint32_t vertices;
    uint32_t flags;
    if (!read(&name_size, sizeof(name_size)) || name_size == 0 || name_size > 4096) {
      return false;
    }
    string name(name_size, '\0');
    if (!read(name.data(), name_size) || !read(&vertices, sizeof(vertices)) ||
        !read(&flags, sizeof(flags)) || vertices % 3 != 0 || flags > 3)
    {
      return false;
    }
    const auto object = objects.find(name);
    if (object == objects.end() || !object->second->get_geometry()->is_mesh()) {
      return false;
    }
    auto *mesh = static_cast<Mesh *>(object->second->get_geometry());
    const bool rebuild = vertices != mesh->num_verts() || (flags & 2) != 0;
    static_assert(sizeof(packed_float3) == 3 * sizeof(float));
    vector<packed_float3> positions(vertices), normals(vertices);
    const size_t bytes = size_t(vertices) * sizeof(packed_float3);
    if (!read(positions.data(), bytes) || !read(normals.data(), bytes)) {
      return false;
    }
    if (rebuild) {
      mesh->attributes.find(ATTR_STD_POSITION)->remove_motion();
      mesh->resize_mesh(vertices, vertices / 3);
      std::iota(mesh->get_triangles().begin(), mesh->get_triangles().end(), 0);
      std::ranges::fill(mesh->get_smooth(), true);
      std::ranges::fill(mesh->get_shader(), 0);
      mesh->tag_triangles_modified();
      mesh->tag_smooth_modified();
      mesh->tag_shader_modified();
    }
    Attribute *position = mesh->attributes.find(ATTR_STD_POSITION);
    if (motion && consecutive && !rebuild) {
      mesh->set_motion_steps(3);
      if (!position->has_motion()) {
        position->add_motion(mesh);
      }
      std::copy_n(mesh->get_position(), vertices, position->data_for_write<packed_float3>(1));
      std::copy_n(positions.data(), vertices, position->data_for_write<packed_float3>(2));
    }
    else if (position->has_motion()) {
      position->remove_motion();
    }
    std::copy_n(positions.data(), vertices, mesh->get_position_for_write());
    mesh->tag_position_modified();
    Attribute *normal = mesh->attributes.add(ATTR_STD_VERTEX_NORMAL);
    packed_normal *normal_data = normal->data_for_write<packed_normal>();
    for (uint32_t vertex = 0; vertex < vertices; ++vertex) {
      normal_data[vertex] = packed_normal(normals[vertex]);
    }
    if ((flags & 1) != 0) {
      Attribute *uv = mesh->attributes.add(ATTR_STD_UV);
      if (!read(uv->data_for_write<float2>(), size_t(vertices) * sizeof(float2))) {
        return false;
      }
    }
    mesh->tag_update(scene, rebuild);
  }
  return input.peek() == std::char_traits<char>::eof();
}

CCL_NAMESPACE_END
