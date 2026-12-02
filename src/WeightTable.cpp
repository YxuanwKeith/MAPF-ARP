#include "WeightTable.h"
#include <algorithm>
#include <cmath>

using AgentSet = std::unordered_set<int>;

void WeightTable::reset()
{
    vertex_table.clear();
    edge_table.clear();
    goal_table.clear();
    location_time_index.clear();
    hard_goal_markers.clear();
    vertex_conflicts.clear();
    edge_conflicts.clear();
    goal_conflicts.clear();
    conflict_penalty = 0;
}

void WeightTable::insertVertex(int agent_id, int loc, int timestep)
{
    TimeStepKey key{loc, timestep};
    auto& entry = vertex_table[key];

    entry.agents.insert(agent_id);
    if (entry.agents.size() == 1)
        location_time_index[loc].insert(timestep);

    if (entry.agents.size() == 2)
    {
        WeightConflict conf;
        conf.type = WeightConflict::Type::Vertex;
        conf.vertex = key;
        vertex_conflicts[key] = std::move(conf);
    }

    conflict_penalty += (entry.agents.size() > 1) * (base_penalty + entry.penalty);

    GoalKey goal_key{loc};
    auto goal_it = goal_table.find(goal_key);
    if (goal_it != goal_table.end())
    {
        if (goal_it->second.goal_time != -1 && goal_it->second.goal_time < timestep) {
            goal_it->second.agent_times.insert(AgentTimeNode{agent_id, timestep});
            if (goal_it->second.agent_times.size() == 1) {
                WeightConflict conf;
                conf.type = WeightConflict::Type::Goal;
                conf.goal = goal_key;
                goal_conflicts[goal_key] = std::move(conf);
            }
            conflict_penalty += (base_penalty + goal_it->second.penalty);
        }
    }
}

void WeightTable::insertEdge(int agent_id, int from, int to, int timestep)
{
    EdgeKey key{from, to, timestep};
    auto& entry = edge_table[key];
    entry.agents.insert(agent_id);

    if (entry.agents.size() == 2)
    {
        WeightConflict conf;
        conf.type = WeightConflict::Type::Edge;
        conf.edge = key;
        edge_conflicts[key] = std::move(conf);
    }

    conflict_penalty += (entry.agents.size() > 1) * (base_penalty + entry.penalty);
}

void WeightTable::insertGoal(int agent_id, int loc, int time)
{
    GoalKey key{loc};
    auto& entry = goal_table[key];
    entry.goal_time = time;
    calcGoalAgent(loc, time, entry.agent_times);
    if (entry.agent_times.size() > 0)
    {
        WeightConflict conf;
        conf.type = WeightConflict::Type::Goal;
        conf.goal = key;
        goal_conflicts[key] = std::move(conf);
    }

    conflict_penalty += (entry.agent_times.size()) * (base_penalty + entry.penalty);
}

void WeightTable::eraseVertex(int agent_id, int loc, int timestep)
{
    TimeStepKey key{loc, timestep};
    auto& entry = vertex_table[key];

    conflict_penalty -= (entry.agents.size() > 1) * (base_penalty + entry.penalty);

    entry.agents.erase(agent_id);
    if (entry.agents.empty())
    {
        auto idx_it = location_time_index.find(key.location);
        idx_it->second.erase(key.timestep);
    }
    if (entry.agents.size() == 1) {
        vertex_conflicts.erase(key);
    }

    GoalKey goal_key{loc};
    auto goal_entry = goal_table.find(goal_key);

    if (goal_entry != goal_table.end())
    {
        if (goal_entry->second.goal_time != -1 && goal_entry->second.goal_time < timestep) {
            size_t removed = goal_entry->second.agent_times.erase(AgentTimeNode{agent_id, timestep});
            if (removed > 0)
            {
                if (goal_entry->second.agent_times.size() == 0) {
                    goal_conflicts.erase(goal_key);
                }
                conflict_penalty -= (base_penalty + goal_entry->second.penalty);
            }
        }
    }
}

void WeightTable::eraseEdge(int agent_id, int from, int to, int timestep)
{
    EdgeKey key{from, to, timestep};
    auto& entry = edge_table[key];

    conflict_penalty -= (entry.agents.size() > 1) * (base_penalty + entry.penalty);

    entry.agents.erase(agent_id);
    if (entry.agents.size() == 1) {
        edge_conflicts.erase(key);
    }
}

void WeightTable::eraseGoal(int agent_id, int loc, int time)
{
    GoalKey key{loc};
    auto& entry = goal_table[key];

    if (!entry.agent_times.empty())
    {
        conflict_penalty -= entry.agent_times.size() * (base_penalty + entry.penalty);
        entry.agent_times.clear();
    }
    entry.goal_time = -1;

    goal_conflicts.erase(key);
    hard_goal_markers.erase(key);
}

void WeightTable::insertPath(int agent_id, const Path& path)
{
    for (size_t t = 0; t < path.size(); t++)
    {
        insertVertex(agent_id, path[t].location, (int)t);
        if (t > 0)
        {
            auto from = path[t - 1].location;
            auto to = path[t].location;
            insertEdge(agent_id, from, to, (int)t);
        }
    }
    if (!path.empty())
        insertGoal(agent_id, path.back().location, (int)path.size() - 1);
}

void WeightTable::erasePath(int agent_id, const Path& path)
{
    for (size_t t = 0; t < path.size(); t++)
    {
        eraseVertex(agent_id, path[t].location, (int)t);
        if (t > 0)
        {
            auto from = path[t - 1].location;
            auto to = path[t].location;
            eraseEdge(agent_id, from, to, (int)t);
        }
    }
    if (!path.empty())
        eraseGoal(agent_id, path.back().location, (int)path.size() - 1);
}

double WeightTable::getVertexPenalty(int loc, int timestep) const
{
    TimeStepKey key{loc, timestep};
    auto it = vertex_table.find(key);
    if (it != vertex_table.end()) {
        int agent_count = it->second.agents.size();
        if (agent_count > 0) return it->second.penalty + base_penalty;
    }
    return 0;
}

double WeightTable::getEdgePenalty(int from, int to, int timestep) const
{
    EdgeKey key{from, to, timestep};
    auto it = edge_table.find(key);
    if (it != edge_table.end()) {
        int agent_count = it->second.agents.size();
        if (agent_count > 0) return it->second.penalty + base_penalty;
    }
    return 0;
}

double WeightTable::getGoalPenalty(int loc, int timestep) const
{
    int agent_count = calcGoalAgentCount(loc, timestep);
    if (agent_count > 0) {
        GoalKey key{loc};
        auto it = goal_table.find(key);
        if (it == goal_table.end()) 
            return agent_count * base_penalty;
        return agent_count * (it->second.penalty + base_penalty);
    }
    return 0;
}

double WeightTable::getGoalPassPenalty(int loc, int timestep) const
{
    GoalKey key{loc};
    auto it = goal_table.find(key);
    if (it != goal_table.end())
    {
        int goal_time = it->second.goal_time;
        if (goal_time != -1 && timestep > goal_time)
            return it->second.penalty + base_penalty;
    }
    return 0;
}

std::vector<int> WeightTable::getGoalAgents(int loc, int timestep) const
{
    GoalKey key{loc};
    auto it = goal_table.find(key);
    if (it == goal_table.end())
        return {};
    set<int> agents;
    for (const auto& agent_time : it->second.agent_times) {
        agents.insert(agent_time.agent_id);
    }
    return std::vector<int>(agents.begin(), agents.end());
}

void WeightTable::calcGoalAgent(int loc, int goal_time, AgentTimeNodes& agent_times) const
{
    agent_times.clear();
    auto it_idx = location_time_index.find(loc);
    if (it_idx == location_time_index.end())
        return;
    for (auto timestep : it_idx->second) {
        if (goal_time == -1 || timestep > goal_time) {
            TimeStepKey key{loc, timestep};
            auto it = vertex_table.find(key);
            if (it != vertex_table.end()) {
                for (auto agent_id : it->second.agents) {
                    agent_times.insert(AgentTimeNode{agent_id, timestep});
                }
            }
        }
    }
}

int WeightTable::calcGoalAgentCount(int loc, int goal_time) const
{
    int count = 0;
    auto it_idx = location_time_index.find(loc);
    if (it_idx == location_time_index.end())
        return 0;
    for (auto timestep : it_idx->second) {
        if (goal_time == -1 || timestep > goal_time) {
            TimeStepKey vkey{loc, timestep};
            auto it = vertex_table.find(vkey);
            if (it != vertex_table.end()) {
                count += static_cast<int>(it->second.agents.size());
            }
        }
    }
    return count;
}

void WeightTable::addPenalty(const TimeStepKey& key, double delta)
{
    auto& entry = vertex_table[key];
    entry.penalty += delta;
}

void WeightTable::addPenalty(const EdgeKey& key, double delta)
{
    auto& entry = edge_table[key];
    entry.penalty += delta;
}

void WeightTable::addPenalty(const GoalKey& key, double delta)
{
    auto& entry = goal_table[key];
    entry.penalty += delta;
}

void WeightTable::reducePenalties(double factor, double goal_penalty_threshold)
{
    if (factor < 0.0)
        factor = 0.0;
    else if (factor >= 1.0) return;

    auto scale_value = [&](double value) {
        double scaled = std::floor(value * factor);
        return scaled < 0 ? 0 : scaled;
    };

    for (auto& entry : vertex_table)
    {
        entry.second.penalty = scale_value(entry.second.penalty);
    }
    for (auto& entry : edge_table)
    {
        entry.second.penalty = scale_value(entry.second.penalty);
    }
    for (auto& entry : goal_table)
    {
        if (goal_penalty_threshold >= 0 &&
            entry.second.penalty >= goal_penalty_threshold)
            continue;
        entry.second.penalty = scale_value(entry.second.penalty);
    }

    recomputeConflictPenalty();
}

void WeightTable::scaleCosts(double factor)
{
    if (factor <= 0.0)
        return;

    base_penalty *= factor;
    for (auto& entry : vertex_table)
        entry.second.penalty *= factor;
    for (auto& entry : edge_table)
        entry.second.penalty *= factor;
    for (auto& entry : goal_table)
        entry.second.penalty *= factor;

    recomputeConflictPenalty();
}

void WeightTable::setBasePenalty(double value)
{
    base_penalty = value;
    recomputeConflictPenalty();
}

std::vector<int> WeightTable::getVertexAgents(int loc, int timestep) const
{
    TimeStepKey key{loc, timestep};
    auto it = vertex_table.find(key);
    if (it == vertex_table.end())
        return {};
    return std::vector<int>(it->second.agents.begin(), it->second.agents.end());
}

std::vector<int> WeightTable::getEdgeAgents(int from, int to, int timestep) const
{
    EdgeKey key{from, to, timestep};
    auto it = edge_table.find(key);
    if (it == edge_table.end())
        return {};
    return std::vector<int>(it->second.agents.begin(), it->second.agents.end());
}

void WeightTable::recomputeConflictPenalty()
{
    conflict_penalty = 0;
    for (const auto& entry : vertex_table)
    {
        auto agent_count = entry.second.agents.size();
        if (agent_count > 1)
        {
            conflict_penalty += (entry.second.penalty + base_penalty) * (agent_count - 1);
        }
    }
    for (const auto& entry : edge_table)
    {
        auto agent_count = entry.second.agents.size();
        if (agent_count > 1)
        {
            conflict_penalty += (entry.second.penalty + base_penalty) * (agent_count - 1);
        }
    }
    for (const auto& entry : goal_table)
    {
        auto agent_count = entry.second.agent_times.size();
        if (agent_count > 0)
        {
            conflict_penalty += (entry.second.penalty + base_penalty) * agent_count;
        }
    }
}
